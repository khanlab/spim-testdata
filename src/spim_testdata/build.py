"""Build a test dataset from a recipe (recipes/*.yaml) and a source scan.

mode crop:   real raw tiles of a Blaze scan: some neighbouring tiles, cropped in
             z and y (around the seam of two rows) and binned.
mode retile: a stitched Imaris file, binned and cut into overlapping tiles again,
             with known position errors, shading and tile gains.
"""

from __future__ import annotations

import hashlib
import json
import logging
import shutil
from pathlib import Path

import numpy as np
import tifffile

from . import blaze, volume
from .bids import write_bids

log = logging.getLogger("spim_testdata")


def load_channels(recipe) -> list:
    return [blaze.Channel(**c) for c in recipe["channels"]]


def shading(ny: int, nx: int, strength: float) -> np.ndarray:
    """1 in the middle of the tile, less towards the edges (mostly in y, the long
    axis of the camera), mean 1."""
    y = np.linspace(-1, 1, ny)[:, None]
    x = np.linspace(-1, 1, nx)[None]
    f = (1 - strength * y**2) * (1 - strength / 3 * x**2)
    return (f / f.mean()).astype(np.float32)


# ---------------------------------------------------------------------------
# real tiles
# ---------------------------------------------------------------------------


def build_crop(recipe: dict, source: Path, out: Path) -> dict:
    p = recipe["crop"]
    channels = load_channels(recipe)
    rows, cols, (z0, z1), y_keep = p["rows"], p["cols"], p["z"], p["y_keep"]
    bz, by, bx = p["bin"]
    if len(rows) != 2 or rows[1] != rows[0] + 1:
        raise ValueError("crop: rows must be two neighbours (the seam is kept)")
    if cols != list(range(cols[0], cols[0] + len(cols))):
        raise ValueError("crop: cols must be neighbours")
    _, files = blaze.scan_folder(source)
    info = blaze.MeasurementInfo.read(source / blaze.MEASUREMENT_INFO)
    first = blaze.Stack(files[rows[0], cols[0], 0])
    ny, nx = first.plane
    xmls = {
        c: blaze.read_description(files[rows[0], cols[0], c])
        for c in range(len(channels))
    }
    # the pixel sizes in measurementInfo.txt are rounded
    pix = {
        a: float(blaze.re.search(rf'PhysicalSize{a}="([^"]+)"', xmls[0])[1])
        for a in "XYZ"
    }
    num = lambda a, k: info.number("xyz-Table", a, k)  # noqa: E731
    nr, nc = int(num("Y", "Number steps")), int(num("X", "Number steps"))
    step_y = (num("Y", "End pos") - num("Y", "Start pos")) / (nr - 1)
    step_x = (num("X", "End pos") - num("X", "Start pos")) / (nc - 1)
    ov = [ny - step_y / pix["Y"], nx - step_x / pix["X"]]
    overlap = [round(v) for v in ov]
    if max(abs(a - b) for a, b in zip(ov, overlap)) > 0.05:
        raise ValueError(f"tile overlap is not a whole number of pixels: {ov}")
    for v, b, what in (
        (z1 - z0, bz, "planes"),
        (y_keep, by, "y_keep"),
        (nx, bx, "tile width"),
        (overlap[0], by, "y overlap"),
        (overlap[1], bx, "x overlap"),
    ):
        if v % b:
            raise ValueError(f"crop: {what} = {v} is not a multiple of the bin {b}")
    # keep the y_keep pixels next to the seam: the end of the first row (rows go
    # up in world y) and the start of the second
    y0 = {rows[0]: ny - y_keep, rows[1]: 0}
    stage_y0 = num("Y", "End pos") - rows[0] * step_y - y0[rows[0]] * pix["Y"]
    grid = blaze.Grid(
        n_rows=2,
        n_cols=len(cols),
        tile_zyx=((z1 - z0) // bz, y_keep // by, nx // bx),
        spacing_zyx=(pix["Z"] * bz, pix["Y"] * by, pix["X"] * bx),
        overlap_yx=(overlap[0] // by, overlap[1] // bx),
        stage_x0=num("X", "Start pos") + cols[0] * step_x,
        stage_y0=stage_y0,
        z_start=num("Z", "Start pos") - z0 * pix["Z"],
    )
    log.info("crop: %s", grid)

    def read_tile(row, col, c):
        r = rows[row]
        d = blaze.Stack(files[r, cols[col], c]).read(z0, z1)
        d = d[:, y0[r] : y0[r] + y_keep]
        log.info("tile [%d x %d] C%d read", r, cols[col], c)
        return volume.bin_mean(d, (bz, by, bx))

    created = blaze.re.search(r"<CreationDate>([^<]+)", xmls[0])[1]
    blaze.write_folder(
        out / "tiles",
        grid,
        channels,
        recipe["prefix"],
        recipe["title"],
        created,
        read_tile,
        (info, xmls),
    )
    return {
        "source": {
            "tiles": [[r, c] for r in rows for c in cols],
            "planes": [z0, z1],
            "y_pixels": {str(r): [y0[r], y0[r] + y_keep] for r in rows},
            "binning_zyx": [bz, by, bx],
            "voxel_um_zyx": [pix["Z"], pix["Y"], pix["X"]],
        },
        **describe(grid),
    }


def describe(grid) -> dict:
    return {
        "tiles": {
            "grid_rows_cols": [grid.n_rows, grid.n_cols],
            "shape_zyx": list(map(int, grid.tile_zyx)),
            "voxel_um_zyx": list(grid.spacing_zyx),
            "overlap_px_yx": list(map(int, grid.overlap_yx)),
        }
    }


# ---------------------------------------------------------------------------
# tiles cut from a stitched volume
# ---------------------------------------------------------------------------


def tile_length(total: int, n: int, overlap: int) -> int:
    """Largest tile length for which n tiles with this overlap fit in total."""
    return (total + (n - 1) * overlap) // n


def build_retile(recipe: dict, source: Path, out: Path) -> dict:
    p = recipe["retile"]
    channels = load_channels(recipe)
    im = volume.Imaris(source)
    if im.n_channels != len(channels):
        raise ValueError(f"{im.n_channels} channels in the file, {len(channels)} named")
    flip = p.get("flip", [])
    vols = []
    for c in range(len(channels)):
        v = im.read_binned(p["level"], c, p["bin"])
        vols.append(np.flip(v, ["zyx".index(a) for a in flip]) if flip else v)
        log.info("channel %d: %s", c, v.shape)
    vol = np.stack(vols)
    _, _, factors = im.level(p["level"], 0)
    # the file's voxel size has rounding errors from its extents
    base = [round(s, 4) for s in im.spacing]
    spacing = [s * f * b for s, f, b in zip(base, factors, p["bin"])]

    # position errors up to `jitter` voxels, whole voxels; the volume is trimmed
    # by as much, so that every tile is inside
    rng = np.random.default_rng(p.get("seed", 0))
    n_rows, n_cols = p["grid"]
    oy, ox = p["overlap"]
    jz, jy, jx = p["jitter"]
    ny = tile_length(vol.shape[2] - 2 * jy, n_rows, oy)
    nx = tile_length(vol.shape[3] - 2 * jx, n_cols, ox)
    nz = vol.shape[1] - 2 * jz
    flat = shading(ny, nx, p["shading"])
    # stage frame of the source: x along the extents, y against them once flipped
    if flip != ["y"]:
        raise ValueError("retile: only `flip: [y]` has a defined stage frame")
    grid = blaze.Grid(
        n_rows=n_rows,
        n_cols=n_cols,
        tile_zyx=(nz, ny, nx),
        spacing_zyx=tuple(spacing),
        overlap_yx=(oy, ox),
        stage_x0=im.ext_min[2] + jx * spacing[2],
        stage_y0=im.ext_max[1] - jy * spacing[1],
        z_start=im.ext_max[0] - jz * spacing[0],
    )
    log.info("retile: %s", grid)
    truth = []
    for row in range(n_rows):
        for col in range(n_cols):
            shift = [0, 0, 0]
            if (row, col) != (0, 0):
                shift = [int(rng.integers(-j, j + 1)) for j in (jz, jy, jx)]
            gain = 1 + p["gain"] * float(rng.uniform(-1, 1))
            truth.append(
                {
                    "tile": f"[{row:02d} x {col:02d}]",
                    "offset_px_zyx": shift,
                    "offset_um_zyx": [round(a * s, 4) for a, s in zip(shift, spacing)],
                    "gain": round(gain, 4),
                }
            )

    def read_tile(row, col, c):
        t = truth[row * n_cols + col]
        o = [
            jz + t["offset_px_zyx"][0],
            jy + row * (ny - oy) + t["offset_px_zyx"][1],
            jx + col * (nx - ox) + t["offset_px_zyx"][2],
        ]
        d = vol[c, o[0] : o[0] + nz, o[1] : o[1] + ny, o[2] : o[2] + nx]
        d = d.astype(np.float32) * (flat * t["gain"])
        return np.rint(np.clip(d, 0, 65535)).astype(np.uint16)

    blaze.write_folder(
        out / "tiles",
        grid,
        channels,
        recipe["prefix"],
        recipe["title"],
        recipe["created"],
        read_tile,
    )
    (out / "truth").mkdir(exist_ok=True)
    tifffile.imwrite(out / "truth" / "flatfield.tif", flat)
    (out / "truth" / "tiles.json").write_text(
        json.dumps(
            {
                "description": "Known errors put into the tiles. A tile's true origin "
                "is its stage position plus offset_um_zyx, in world coordinates "
                "(z, y, x) = (0, -stage_y, stage_x); tile = reference * flatfield * "
                "gain, rounded.",
                "tiles": truth,
            },
            indent=1,
        )
    )
    full = [nz, n_rows * (ny - oy) + oy, n_cols * (nx - ox) + ox]
    ref = vol[:, jz : jz + full[0], jy : jy + full[1], jx : jx + full[2]]
    write_volumes(recipe, out, ref, spacing, (0.0, -grid.stage_y0, grid.stage_x0))
    return {
        "source": {
            "level": p["level"],
            "binning_zyx": [f * b for f, b in zip(factors, p["bin"])],
            "voxel_um_zyx": base,
            "flipped": flip,
        },
        **describe(grid),
        "volume": {"shape_zyx": full, "voxel_um_zyx": spacing},
    }


# ---------------------------------------------------------------------------
# volumes, BIDS, packing
# ---------------------------------------------------------------------------


def write_volumes(recipe, out: Path, data, spacing, origin) -> None:
    """The stitched volume as OME-Zarr 0.4 (c, z, y, x), .ozx (0.5; t, c, z, y, x as
    SPIMprep writes it) and Imaris."""
    from spimprep_core.io.imaris import zarr_to_ims

    channels = load_channels(recipe)
    name, orient = recipe["name"], recipe["orientation"]
    z4 = volume.write_ome_zarr(
        out / f"{name}.ome.zarr", data, spacing, origin, channels, orient
    )
    z5 = volume.write_ome_zarr(
        out / "tmp05.ome.zarr",
        data,
        spacing,
        origin,
        channels,
        orient,
        ngff="0.5",
        time_axis=True,
    )
    volume.write_ozx(z5, out / f"{name}.ozx")
    shutil.rmtree(z5)
    zarr_to_ims(
        str(z4),
        str(out / f"{name}.ims"),
        channel_names=[c.name for c in channels],
        channel_colors=[c.color for c in channels],
        image_name=name,
    )


def add_stitched(recipe, out: Path, stitched: Path) -> dict:
    """Volumes of a crop dataset, from SPIMprep's OME-Zarr output."""
    import zarr

    root = zarr.open_group(str(stitched), mode="r")
    ms = dict(root.attrs)["multiscales"][0]
    tr = ms["datasets"][0]["coordinateTransformations"]
    spacing = next(t["scale"] for t in tr if t["type"] == "scale")[-3:]
    origin = next(t["translation"] for t in tr if t["type"] == "translation")[-3:]
    data = root[ms["datasets"][0]["path"]][:]
    while data.ndim > 4:
        data = data[0]
    write_volumes(recipe, out, data, spacing, origin)
    return {
        "volume": {"shape_zyx": list(data.shape[1:]), "voxel_um_zyx": list(spacing)}
    }


def finish(recipe: dict, out: Path, record: dict) -> None:
    from importlib.metadata import version

    record = {
        "name": recipe["name"],
        "description": recipe["description"],
        "derived_from": recipe["derived_from"],
        "generated_by": f"spim-testdata {version('spim-testdata')}",
        "spimprep_core": version("spimprep-core"),
        "xyz_orientation": recipe["orientation"],
        "channels": recipe["channels"],
        **record,
    }
    (out / "dataset.json").write_text(json.dumps(record, indent=1) + "\n")


def pack(recipe: dict, out: Path, dest: Path) -> list:
    """The files to share: tiles and BIDS as zip files, .ims and .ozx as they are."""
    name = recipe["name"]
    dest.mkdir(parents=True, exist_ok=True)
    stage = out / "pack" / f"{name}_tiles"
    if stage.parent.exists():
        shutil.rmtree(stage.parent)
    stage.mkdir(parents=True)
    shutil.copy(out / "dataset.json", stage)
    (stage / "tiles").symlink_to((out / "tiles").resolve())
    if (out / "truth").exists():
        (stage / "truth").symlink_to((out / "truth").resolve())
    made = [dest / f"{name}_tiles.zip", dest / f"{name}_bids.zip"]
    # rglob does not follow links, so copy names through a real tree
    real = out / "pack" / "real" / f"{name}_tiles"
    shutil.copytree(stage, real, copy_function=_link)
    volume.zip_folder(real, made[0])
    bids = out / "pack" / "real" / f"{name}_bids"
    write_bids(recipe, out, bids, link=_link)
    volume.zip_folder(bids, made[1])
    for ext in ("ims", "ozx"):
        shutil.copyfile(out / f"{name}.{ext}", dest / f"{name}.{ext}")
        made.append(dest / f"{name}.{ext}")
    shutil.rmtree(out / "pack")
    return made


def _link(src, dst):
    import os

    try:
        os.link(os.path.realpath(src), dst)
    except OSError:
        shutil.copyfile(src, dst)
    return dst


def checksums(dest: Path) -> None:
    lines = []
    for p in sorted(dest.iterdir()):
        if p.is_file() and p.name != "SHA256SUMS":
            h = hashlib.sha256()
            with open(p, "rb") as f:
                while b := f.read(1 << 22):
                    h.update(b)
            lines.append(f"{h.hexdigest()}  {p.name}\n")
    (dest / "SHA256SUMS").write_text("".join(lines))
