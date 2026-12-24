"""Write (and read) UltraMicroscope Blaze acquisition folders: one OME-TIFF
z-stack per tile and channel plus measurementInfo.txt.

The TIFFs have the byte layout of the acquisition software, because the fast
readers rely on it: uncompressed strips of at most 8 KiB, each plane followed by
its IFD at a constant stride, and the first IFD with the OME-XML at the end of
the file.

Conventions (as in SPIMprep): in ``Blaze[RR x CC]`` the first index steps along
y and the second along x. A tile's world origin (z, y, x) is
(0, -stage_y, stage_x); row 00 is at the *End* position of the y tiling.
"""

from __future__ import annotations

import re
import struct
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from xml.etree import ElementTree

import numpy as np
import tifffile

ZSTACK_RE = re.compile(
    r"^(?P<prefix>.+)_Blaze\[(?P<row>\d+) x (?P<col>\d+)\]_C(?P<c>\d+)\.ome\.tif$"
)
MEASUREMENT_INFO = "measurementInfo.txt"


def tile_name(prefix: str, row: int, col: int, c: int) -> str:
    return f"{prefix}_Blaze[{row:02d} x {col:02d}]_C{c:02d}.ome.tif"


# ---------------------------------------------------------------------------
# TIFF
# ---------------------------------------------------------------------------


def _ifd(entries, offset: int, next_ifd: int) -> bytes:
    """Classic little-endian IFD at offset, with its out-of-line values behind it.
    entries: (tag, type, values) with type 2 (ASCII bytes), 3 (u16) or 4 (u32)."""
    head = struct.pack("<H", len(entries))
    extra_at = offset + 2 + 12 * len(entries) + 4
    extra = b""
    for tag, typ, values in sorted(entries, key=lambda e: e[0]):
        if typ == 2:
            data, count = values + b"\0", len(values) + 1
        else:
            data = struct.pack(f"<{len(values)}{'H' if typ == 3 else 'I'}", *values)
            count = len(values)
        if len(data) <= 4:
            value = data.ljust(4, b"\0")
        else:
            value = struct.pack("<I", extra_at + len(extra))
            extra += data + b"\0" * (len(data) % 2)
        head += struct.pack("<HHI", tag, typ, count) + value
    return head + struct.pack("<I", next_ifd) + extra


def write_stack(path, data: np.ndarray, description: str, datetime: str) -> None:
    data = np.ascontiguousarray(data, dtype="<u2")
    nz, ny, nx = data.shape
    row_bytes = nx * 2
    plane = ny * row_bytes
    rps = max(1, 8192 // row_bytes)
    counts = [min(rps, ny - r) * row_bytes for r in range(0, ny, rps)]
    starts = np.concatenate([[0], np.cumsum(counts)[:-1]]).astype(int)

    def entries(z, at, first=False):
        e = [
            (256, 3, [nx]),
            (257, 3, [ny]),
            (258, 3, [16]),
            (259, 3, [1]),
            (262, 3, [1]),
            (272, 2, b"995"),
            (273, 4, [int(at + s) for s in starts]),
            (274, 3, [1]),
            (277, 3, [1]),
            (278, 3, [rps]),
            (279, 4, counts),
            (284, 3, [1]),
            (305, 2, b"ImSpector"),
            (306, 2, datetime.encode()),
            (339, 3, [1]),
            (32997, 4, [1]),
        ]
        if first:
            e.append((270, 2, description.encode("utf-8")))
        return e

    plane_pad = plane + plane % 4
    ifd_size = len(_ifd(entries(0, 0), 0, 0))
    ifd_size += -ifd_size % 4
    stride = plane_pad + ifd_size
    end = 8 + nz * stride
    if end + len(description) + 65536 > 2**32:
        raise ValueError("stack too large for a classic TIFF")
    with open(path, "wb") as f:
        f.write(struct.pack("<2sHI", b"II", 42, end))
        for z in range(nz):
            at = 8 + z * stride
            f.write(data[z].tobytes().ljust(plane_pad, b"\0"))
            if z == 0:  # its IFD is at the end of the file
                f.write(b"\0" * ifd_size)
            else:
                nxt = at + stride + plane_pad if z + 1 < nz else 0
                f.write(_ifd(entries(z, at), at + plane_pad, nxt).ljust(ifd_size, b"\0"))
        first_next = 8 + stride + plane_pad if nz > 1 else 0
        f.write(_ifd(entries(0, 8, first=True), end, first_next))


def read_description(path) -> str:
    with tifffile.TiffFile(str(path), _multifile=False) as tf:
        return tf.pages.first.description


class Stack:
    """Planes of an uncompressed z-stack at a constant stride."""

    def __init__(self, path):
        self.path = Path(path)
        with tifffile.TiffFile(str(path), _multifile=False) as tf:
            p0, p1 = tf.pages.first, tf.pages[1]
            if p0.compression != 1 or p0.dtype != np.uint16:
                raise ValueError(f"{path}: not an uncompressed uint16 stack")
            self.start = p0.dataoffsets[0]
            self.stride = p1.dataoffsets[0] - self.start
            self.plane = p0.shape
            m = re.search(r'SizeZ="(\d+)"', p0.description)
            self.nz = int(m.group(1))

    def read(self, z0: int, z1: int) -> np.ndarray:
        ny, nx = self.plane
        if not 0 <= z0 < z1 <= self.nz:
            raise ValueError(f"planes {z0}:{z1} outside 0:{self.nz}")
        out = np.empty((z1 - z0, ny, nx), np.uint16)
        with open(self.path, "rb") as f:
            for i, z in enumerate(range(z0, z1)):
                f.seek(self.start + z * self.stride)
                out[i] = np.frombuffer(f.read(ny * nx * 2), "<u2").reshape(ny, nx)
        return out


# ---------------------------------------------------------------------------
# measurementInfo.txt
# ---------------------------------------------------------------------------


class MeasurementInfo:
    """The tab-indented tree of measurementInfo.txt, editable by path; entries
    that are not set keep their line as it was."""

    def __init__(self, text: str):
        self.lines = [ln for ln in text.replace("\r", "").split("\n")]

    @classmethod
    def read(cls, path):
        return cls(Path(path).read_bytes().decode("latin-1"))

    def _paths(self):
        path: list = []
        for i, line in enumerate(self.lines):
            if not line.strip():
                continue
            depth = len(line) - len(line.lstrip("\t"))
            key, _, value = line[depth:].partition("\t")
            path = path[:depth] + [key.strip()]
            yield i, tuple(path), depth, key, value

    def get(self, *path) -> str:
        for _, p, _, _, value in self._paths():
            if p == path:
                return value.strip()
        raise KeyError(path)

    def set(self, path: tuple, value: str) -> None:
        for i, p, depth, key, _ in self._paths():
            if p == path:
                self.lines[i] = "\t" * depth + key + "\t" + value
                return
        raise KeyError(path)

    def number(self, *path) -> float:
        return float(re.match(r"\s*([-+\d.eE]+)", self.get(*path)).group(1))

    def to_bytes(self) -> bytes:
        return "\r\n".join(self.lines).encode("latin-1")


PLAIN_INFO = """Measurement
\tTitle\t{title}
\tInstrument mode\tUltramicroscope Expert
\tMeasurement mode\tMulti Color Mosaic Acquisition

Experimenter
\tFirst name\tnot specified
\tLast name\tnot specified
\tEmail\tnot specified
\tInstitution\tnot specified
\tGroup\tnot specified

Objective
\tID\tLVBT 4x
\tNA\t0.1

Blaze
{filters}\tZoom\t1.00 x
\tMagnification\t4.00 x

xyz-Table
\tZ\t
\t\tStart pos\t0
\t\tEnd pos\t0
\t\tNumber steps\t0
\t\tSize\t0
\t\tStep size\t0
\tX\t
\t\tStart pos\t0
\t\tEnd pos\t0
\t\tNumber steps\t0
\tY\t
\t\tStart pos\t0
\t\tEnd pos\t0
\t\tNumber steps\t0
\tOverlap\t
\t\tX\t0
\t\tY\t0
\tReq. Overlap\t
\t\tX\t0
\t\tY\t0
\tReq. Sample ROI\t
\t\tX\t0
\t\tY\t0

Physical sizes
\tBlaze X\t0
\tBlaze Y\t0
\txyz-Table Z\t0

Image sizes
\tBlaze X\t0
\tBlaze Y\t0
\txyz-Table Z\t0

Pixel sizes
\tBlaze X\t0
\tBlaze Y\t0
\txyz-Table Z\t0
"""


@dataclass
class Grid:
    """Geometry of a tiled acquisition. Positions in um; z runs downwards, as on
    the instrument (negative step)."""

    n_rows: int
    n_cols: int
    tile_zyx: tuple  # pixels
    spacing_zyx: tuple  # um
    overlap_yx: tuple  # pixels
    # stage position of tile [00 x 00]: x start and y end
    stage_x0: float
    stage_y0: float
    z_start: float = 0.0

    @property
    def step_yx(self) -> tuple:
        return tuple(
            (n - o) * s
            for n, o, s in zip(self.tile_zyx[1:], self.overlap_yx, self.spacing_zyx[1:])
        )

    def stage_xy(self, row: int, col: int) -> tuple:
        sy, sx = self.step_yx
        return self.stage_x0 + col * sx, self.stage_y0 - row * sy

    @property
    def x_range(self):
        return self.stage_x0, self.stage_xy(0, self.n_cols - 1)[0]

    @property
    def y_range(self):
        return self.stage_xy(self.n_rows - 1, 0)[1], self.stage_y0

    @property
    def z_end(self):
        return self.z_start - (self.tile_zyx[0] - 1) * self.spacing_zyx[0]

    @property
    def length_zyx(self):
        return tuple(n * s for n, s in zip(self.tile_zyx, self.spacing_zyx))


@dataclass
class Channel:
    name: str
    excitation: int
    emission: int
    color: str = "FFFFFF"
    colormap: int = 1
    extra: dict = field(default_factory=dict)


def measurement_info(grid: Grid, channels, title: str, template=None) -> bytes:
    """template: MeasurementInfo of the source scan, whose acquisition settings
    (lasers, light sheet, camera) are kept; None writes only what is known."""
    if template is None:
        filters = "".join(
            f"\tEx: {c.excitation} nm  Em: {c.emission} nm\t\n"
            f"\t\tExcitation\t{c.excitation} \n\t\tEmission\t{c.emission} \n"
            for c in channels
        )
        info = MeasurementInfo(PLAIN_INFO.format(title=title, filters=filters))
    else:
        info = template
        info.set(("Measurement", "Title"), title)
    nz, ny, nx = grid.tile_zyx
    sz, sy, sx = grid.spacing_zyx
    lz, ly, lx = grid.length_zyx
    oy, ox = grid.overlap_yx
    um = "µm"
    x0, x1 = grid.x_range
    y0, y1 = grid.y_range
    table = {
        ("Z", "Start pos"): f"{grid.z_start:.2f} {um}",
        ("Z", "End pos"): f"{grid.z_end:.2f} {um}",
        ("Z", "Number steps"): f"{nz} ",
        ("Z", "Size"): f"{-lz:.2f} {um}",
        ("Z", "Step size"): f"{-sz:g} {um} ",
        ("X", "Start pos"): f"{x0:.2f} {um}",
        ("X", "End pos"): f"{x1:.2f} {um}",
        ("X", "Number steps"): f"{grid.n_cols} ",
        ("Y", "Start pos"): f"{y0:.2f} {um}",
        ("Y", "End pos"): f"{y1:.2f} {um}",
        ("Y", "Number steps"): f"{grid.n_rows} ",
        ("Overlap", "X"): f"{ox} px",
        ("Overlap", "Y"): f"{oy} px",
        ("Req. Overlap", "X"): f"{ox} px",
        ("Req. Overlap", "Y"): f"{oy} px",
        ("Req. Sample ROI", "X"): f"{x1 - x0 + lx:.2f} {um}",
        ("Req. Sample ROI", "Y"): f"{y1 - y0 + ly:.2f} {um}",
    }
    for path, v in table.items():
        info.set(("xyz-Table", *path), v)
    for axis, n, s, length in (
        ("Blaze X", nx, sx, lx),
        ("Blaze Y", ny, sy, ly),
        ("xyz-Table Z", nz, -sz, -lz),
    ):
        info.set(("Physical sizes", axis), f"{length:.2f} {um}")
        info.set(("Image sizes", axis), f"{n} pixel")
        info.set(("Pixel sizes", axis), f"{s:.2f} {um}")
    # the percentages of the requested overlap (a second X / Y entry)
    pct = {"X": 100 * ox / nx, "Y": 100 * oy / ny}
    for i, line in enumerate(info.lines):
        if m := re.match(r"^(\t+)([XY])\t[\d.]+ %", line):
            info.lines[i] = f"{m[1]}{m[2]}\t{pct[m[2]]:.0f} %"
    return info.to_bytes()


# ---------------------------------------------------------------------------
# OME-XML
# ---------------------------------------------------------------------------

_NS = uuid.uuid5(uuid.NAMESPACE_URL, "https://github.com/khanlab/spim-testdata")


def file_uuid(name: str) -> str:
    return str(uuid.uuid5(_NS, name)).upper()


PLAIN_XML = """<?xml version="1.0" encoding="UTF-8"?><OME xmlns="http://www.openmicroscopy.org/Schemas/OME/2008-02" xmlns:ca="http://www.openmicroscopy.org/Schemas/CA/2008-02" xmlns:xsi="http://www.w3.org/2001/XMLSchema-instance" xsi:schemaLocation="http://www.openmicroscopy.org/Schemas/OME/2008-02 http://www.openmicroscopy.org/Schemas/OME/2008-02/ome.xsd" UUID="urn:uuid:0">
<Dataset ID="urn:lsid:imspector.Dataset.id:Dataset:0" Name="0"/>
<Image ID="Image:0" Name="0" DefaultPixels="Pixels:0">
<CreationDate>{created}</CreationDate>
<Description>not_specified</Description>
<Pixels ID="Pixels:0" DimensionOrder="XYZCT" PixelType="uint16" BigEndian="false" SizeX="0" SizeY="0" SizeZ="0" SizeT="1" SizeC="0" PhysicalSizeX="0" PhysicalSizeY="0" PhysicalSizeZ="0">
</Pixels>
<ca:CustomAttributes>
<Offset Offset_0="0" Offset_1="0" Offset_2="0" Offset_3="0"/>
<Length Length_0="0" Length_1="0" Length_2="0" Length_3="1.000000"/>
<AxesLabels X="Blaze X" Y="Blaze Y" FirstAxis="xyz-Table Z" SecondAxis="NONE" X-Unit="&amp;#181;m" Y-Unit="&amp;#181;m" FirstAxis-Unit="&amp;#181;m" SecondAxis-Unit=""/>
<ColorMap ColorMap="0"/>
<ExcitationWL ExcitationWL="0"/>
<EmissionWL EmissionWL="0"/>
<InstrumentMode InstrumentMode="Ultramicroscope Expert"/>
<MeasurementMode MeasurementMode="Multi Color Mosaic Acquisition"/>
<Axis0 AxisName="xyz-Table Z" Offset="0" PhysicalUnit="0" Steps="0"/>
<ObjectiveID ObjectiveID="LVBT 4x"/>
<ObjectiveNA ObjectiveNA="0.100000"/>
<ActiveFilterIdx ActiveFilterIdx="0"/>
<IsPartOfMosaic IsPartOfMosaic="1"/>
<TileConfiguration TileConfiguration=""/>
<FilenameAxesMap FilenameAxesMap=""/>
<DataAxis0 AxisName="X" Offset="0" PhysicalUnit="0" Steps="0"/>
<DataAxis1 AxisName="Y" Offset="0" PhysicalUnit="0" Steps="0"/>
<DataAxis2 AxisName="C" Offset="0.000000" PhysicalUnit="1.000000" Steps="0"/>
<DataAxis3 AxisName="xyz-Table Z" Offset="0" PhysicalUnit="0" Steps="0"/>
<DataAxis4 AxisName="xyz-Table X" Offset="0" PhysicalUnit="0" Steps="0"/>
<DataAxis5 AxisName="xyz-Table Y" Offset="0" PhysicalUnit="0" Steps="0"/>
</ca:CustomAttributes>
</Image>
</OME>
"""


def _set_attrs(xml: str, element: str, attrs: dict) -> str:
    """Set attributes of the only <element ...> (error if absent or repeated)."""
    found = list(re.finditer(rf"<{element}(?=[\s>])[^>]*>", xml))
    if len(found) != 1:
        raise ValueError(f"<{element}>: {len(found)} in the OME-XML")
    tag = found[0].group(0)
    for k, v in attrs.items():
        tag, n = re.subn(
            rf'(\s{re.escape(k)}=")[^"]*"', lambda m: f'{m[1]}{v}"', tag, count=1
        )
        if n != 1:
            raise ValueError(f"<{element}>: no attribute {k}")
    return xml[: found[0].start()] + tag + xml[found[0].end() :]


def _set_props(xml: str, props: dict) -> str:
    """Set device properties by fname (all copies; error if there are none)."""
    for k, v in props.items():
        xml, n = re.subn(
            rf'(<prop [^>]*fname="{re.escape(k)}"[^>]* Value=")[^"]*"',
            lambda m: f'{m[1]}{v}"',
            xml,
        )
        if n == 0:
            raise ValueError(f"no property {k!r} in the OME-XML")
    return xml


def ome_xml(
    grid: Grid,
    prefix: str,
    row: int,
    col: int,
    c: int,
    channels,
    title: str,
    created: str,
    template: str | None = None,
) -> str:
    """OME-XML of one tile file. template: XML of the source file of that channel,
    whose device properties are kept apart from the geometry; None writes only
    what is known."""
    nz, ny, nx = grid.tile_zyx
    sz, sy, sx = grid.spacing_zyx
    lz, ly, lx = grid.length_zyx
    stepy, stepx = grid.step_yx
    x, y = grid.stage_xy(row, col)
    x0, x1 = grid.x_range
    y0, y1 = grid.y_range
    zmid = (grid.z_start + grid.z_end) / 2
    nc = len(channels)
    ch = channels[c]
    name = tile_name(prefix, row, col, c)
    uid = file_uuid(name)
    image_id = file_uuid(f"{prefix}[{row} x {col}]")
    xml = PLAIN_XML.format(created=created) if template is None else template
    xml = re.sub(r"<TiffData .*?</TiffData>\s*", "", xml, flags=re.S)
    data = "".join(
        f'<TiffData FirstC="{i}">\n<UUID FileName="{tile_name(prefix, row, col, i)}">'
        f"urn:uuid:{file_uuid(tile_name(prefix, row, col, i))}</UUID>\n</TiffData>\n"
        for i in range(nc)
    )
    xml, n = re.subn(r"(<Pixels [^>]*>\s*)", lambda m: m[1] + data, xml, count=1)
    assert n == 1
    xml = _set_attrs(xml, "OME", {"UUID": f"urn:uuid:{uid}"})
    xml = _set_attrs(
        xml,
        "Dataset",
        {
            "ID": f"urn:lsid:imspector.Dataset.id:Dataset:{file_uuid(prefix)}",
            "Name": title,
        },
    )
    xml = _set_attrs(
        xml,
        "Image",
        # the software names the image after the first channel's file
        {
            "ID": f"Image:{image_id}",
            "Name": tile_name(prefix, row, col, 0),
            "DefaultPixels": f"Pixels:{image_id}",
        },
    )
    xml = _set_attrs(
        xml,
        "Pixels",
        {
            "ID": f"Pixels:{image_id}",
            "SizeX": nx,
            "SizeY": ny,
            "SizeZ": nz,
            "SizeC": nc,
            "PhysicalSizeX": f"{sx:.6f}",
            "PhysicalSizeY": f"{sy:.6f}",
            "PhysicalSizeZ": f"{sz:.6f}",
        },
    )
    xml = _set_attrs(
        xml,
        "Offset",
        {
            "Offset_0": f"{x:.6f}",
            "Offset_1": f"{y:.6f}",
            "Offset_2": f"{zmid:.6f}",
            "Offset_3": f"{zmid:.6f}",
        },
    )
    xml = _set_attrs(
        xml,
        "Length",
        {
            "Length_0": f"{lx:.6f}",
            "Length_1": f"{ly:.6f}",
            "Length_2": f"{-lz:.6f}",
        },
    )
    axes = {
        "Axis0": (zmid, -sz, nz),
        "DataAxis0": (-lx / 2, sx, nx),
        "DataAxis1": (-ly / 2, sy, ny),
        "DataAxis2": (0.0, 1.0, nc),
        "DataAxis3": (zmid, -sz, nz),
        "DataAxis4": ((x0 + x1) / 2, stepx, grid.n_cols),
        "DataAxis5": ((y0 + y1) / 2, -stepy, grid.n_rows),
    }
    for el, (off, unit, steps) in axes.items():
        xml = _set_attrs(
            xml,
            el,
            {"Offset": f"{off:.6f}", "PhysicalUnit": f"{unit:.6f}", "Steps": steps},
        )
    xml = _set_attrs(xml, "ExcitationWL", {"ExcitationWL": ch.excitation})
    xml = _set_attrs(xml, "EmissionWL", {"EmissionWL": ch.emission})
    if template is None:
        xml = _set_attrs(xml, "ColorMap", {"ColorMap": ch.colormap})
        xml = _set_attrs(xml, "ActiveFilterIdx", {"ActiveFilterIdx": c + 1})
    config = "".join(
        f"\n{tile_name(prefix, r, k, i)};;({sxy[0]:.6f}, {sxy[1]:.6f},{i}) "
        for r in range(grid.n_rows)
        for k in range(grid.n_cols)
        for sxy in [grid.stage_xy(r, k)]
        for i in range(nc)
    )
    xml = _set_attrs(xml, "TileConfiguration", {"TileConfiguration": f"{nc} {config}"})
    # the same files with their (channel, column, row) indices
    index = "".join(
        f"{tile_name(prefix, r, k, i)}?{i},{k},{r}/"
        for r in range(grid.n_rows)
        for k in range(grid.n_cols)
        for i in range(nc)
    )
    xml = _set_attrs(xml, "FilenameAxesMap", {"FilenameAxesMap": index})
    if template is not None:
        xml = _set_props(
            xml,
            {
                "ActiveTemplateName": title,
                "Label": title,
                "seq_autosave_prefix": prefix,
                # the manufacturer's calibration tables, not acquisition settings
                "Blaze LightSheetCalibration": "",
                "Blaze FocusOffsets": "",
                "xyz-Table UserRequestedFovSizeX": f"{x1 - x0 + lx:.6f}",
                "xyz-Table UserRequestedFovSizeY": f"{y1 - y0 + ly:.6f}",
                "xyz-Table UserRequestedOverlapInPercentX": f"{100 * grid.overlap_yx[1] / nx:.6f}",
                "xyz-Table UserRequestedOverlapInPercentY": f"{100 * grid.overlap_yx[0] / ny:.6f}",
                "xyz-Table UserRequestedOverlapInPixelX": f"{grid.overlap_yx[1]:.6f}",
                "xyz-Table UserRequestedOverlapInPixelY": f"{grid.overlap_yx[0]:.6f}",
                "xyz-Table XLen": f"{x1 - x0:.6f}",
                "xyz-Table XOff": f"{(x0 + x1) / 2:.6f}",
                "xyz-Table XOvl": f"{grid.overlap_yx[1]:.6f}",
                "xyz-Table XPosMin": f"{x0:.6f}",
                "xyz-Table XPosMax": f"{x1:.6f}",
                "xyz-Table XRes": grid.n_cols,
                "xyz-Table XTilePixels": nx,
                "xyz-Table XWidth": f"{lx:.6f}",
                "xyz-Table YLen": f"{y0 - y1:.6f}",
                "xyz-Table YOff": f"{(y0 + y1) / 2:.6f}",
                "xyz-Table YOvl": f"{grid.overlap_yx[0]:.6f}",
                "xyz-Table YPosMin": f"{y0:.6f}",
                "xyz-Table YPosMax": f"{y1:.6f}",
                "xyz-Table YRes": grid.n_rows,
                "xyz-Table YTilePixels": ny,
                "xyz-Table YWidth": f"{ly:.6f}",
                "xyz-Table ZLen": f"{-lz:.6f}",
                "xyz-Table ZOff": f"{zmid:.6f}",
                "xyz-Table ZPosMin": f"{grid.z_start:.6f}",
                "xyz-Table ZPosMax": f"{grid.z_end:.6f}",
                "xyz-Table ZRes": nz,
            },
        )
    ElementTree.fromstring(xml.encode("utf-8"))  # raises if not well-formed
    if template is not None:
        for old in source_names(template):
            if old.lower() in xml.lower():
                raise ValueError(f"the source scan's {old!r} is still in the OME-XML")
    return xml


def source_names(template: str) -> set:
    """Names in a source scan's OME-XML that must not be in the derived one: its
    file prefix (with and without the time) and the title given by the operator."""
    names = set()
    for m in re.finditer(r'FileName="([^"]+)_Blaze\[', template):
        names |= {m[1], re.sub(r"^\d\d-\d\d-\d\d_", "", m[1])}
    for key in ("ActiveTemplateName", "Label", "seq_autosave_prefix"):
        for m in re.finditer(rf'fname="{key}"[^>]* Value="([^"]+)"', template):
            names.add(m[1])
    names |= set(re.findall(r'<Dataset [^>]*Name="([^"]+)"', template))
    return names


# ---------------------------------------------------------------------------
# folders
# ---------------------------------------------------------------------------


def scan_folder(folder) -> tuple:
    """(prefix, {(row, col, c): path}) of the acquisition in a folder."""
    files, prefixes = {}, set()
    for p in sorted(Path(folder).iterdir()):
        if m := ZSTACK_RE.match(p.name):
            prefixes.add(m["prefix"])
            files[int(m["row"]), int(m["col"]), int(m["c"])] = p
    if len(prefixes) != 1:
        raise ValueError(f"{folder}: {len(prefixes)} Blaze acquisitions, expected 1")
    return prefixes.pop(), files


def write_folder(
    out, grid: Grid, channels, prefix, title, created, read_tile, templates=None
):
    """read_tile(row, col, c) -> (z, y, x) uint16. templates: None, or
    (MeasurementInfo, {c: OME-XML}) of the source acquisition."""
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    info, xmls = templates or (None, {})
    (out / MEASUREMENT_INFO).write_bytes(
        measurement_info(grid, channels, title, info)
    )
    when = created.replace("-", ":").replace("T", " ")
    for row in range(grid.n_rows):
        for col in range(grid.n_cols):
            for c in range(len(channels)):
                data = read_tile(row, col, c)
                assert data.shape == tuple(grid.tile_zyx), (data.shape, grid.tile_zyx)
                xml = ome_xml(
                    grid, prefix, row, col, c, channels, title, created, xmls.get(c)
                )
                write_stack(out / tile_name(prefix, row, col, c), data, xml, when)
    return out
