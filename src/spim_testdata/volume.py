"""Volumes: Imaris reading, block averaging, OME-Zarr and .ozx writing."""

from __future__ import annotations

import json
import os
import shutil
import zipfile
from pathlib import Path

import h5py
import numpy as np
import zarr


def bin_mean(a: np.ndarray, factors) -> np.ndarray:
    """Block average over the last len(factors) axes (remainders dropped),
    rounded, same dtype."""
    lead = a.ndim - len(factors)
    a = a[(slice(None),) * lead + tuple(slice(0, n // f * f) for n, f in zip(a.shape[lead:], factors))]
    shape = list(a.shape[:lead])
    for n, f in zip(a.shape[lead:], factors):
        shape += [n // f, f]
    axes = tuple(lead + 2 * i + 1 for i in range(len(factors)))
    m = a.reshape(shape).mean(axis=axes, dtype=np.float32)
    return np.rint(m).astype(a.dtype)


def _attr(obj, key) -> str:
    return b"".join(np.atleast_1d(obj.attrs[key])).decode("latin-1")


class Imaris:
    """An Imaris file: true sizes (chunks are padded), voxel size and extents."""

    def __init__(self, path):
        self.f = h5py.File(path, "r")
        im = self.f["DataSetInfo/Image"]
        self.shape = tuple(int(_attr(im, k)) for k in "ZYX")
        # x, y, z -> z, y, x
        self.ext_min = tuple(float(_attr(im, f"ExtMin{i}")) for i in (2, 1, 0))
        self.ext_max = tuple(float(_attr(im, f"ExtMax{i}")) for i in (2, 1, 0))
        self.spacing = tuple(
            (b - a) / n for a, b, n in zip(self.ext_min, self.ext_max, self.shape)
        )
        self.n_channels = len(self.f["DataSet/ResolutionLevel 0/TimePoint 0"])

    def level(self, level: int, c: int):
        """(dataset, true shape, downsampling factors zyx) of a level."""
        g = self.f[f"DataSet/ResolutionLevel {level}/TimePoint 0/Channel {c}"]
        shape = tuple(int(_attr(g, f"ImageSize{k}")) for k in "ZYX")
        factors = tuple(round(a / b) for a, b in zip(self.shape, shape))
        return g["Data"], shape, factors

    def read_binned(self, level: int, c: int, bin_zyx, slab=64) -> np.ndarray:
        d, shape, _ = self.level(level, c)
        bz = bin_zyx[0]
        nz = shape[0] // bz * bz
        slab = max(bz, slab // bz * bz)
        return np.concatenate(
            [
                bin_mean(d[z : min(z + slab, nz), : shape[1], : shape[2]], bin_zyx)
                for z in range(0, nz, slab)
            ]
        )


def pyramid_factors(shape_zyx, spacing_zyx, min_size=64):
    """Cumulative factors per level: halve the axes that are finer than twice the
    finest one, while the largest axis is above min_size."""
    levels = [(1, 1, 1)]
    while True:
        f = levels[-1]
        shape = [n // k for n, k in zip(shape_zyx, f)]
        if max(shape) <= min_size * 2:
            return levels
        sp = [s * k for s, k in zip(spacing_zyx, f)]
        halve = [s < 2 * min(sp) and n >= 2 for s, n in zip(sp, shape)]
        levels.append(tuple(k * 2 if h else k for k, h in zip(f, halve)))


def write_ome_zarr(
    path, data: np.ndarray, spacing_zyx, origin_zyx, channels, orientation, ngff="0.4", time_axis=False
):
    """data: (c, z, y, x) uint16. ngff 0.4 (Zarr v2) or 0.5 (Zarr v3). time_axis:
    axes t, c, z, y, x, as SPIMprep writes them, else c, z, y, x. origin: world
    position (um) of the first voxel's centre."""
    path = Path(path)
    if path.exists():
        shutil.rmtree(path)
    v2 = ngff == "0.4"
    t = 1 if time_axis else 0
    root = zarr.open_group(str(path), mode="w", zarr_format=2 if v2 else 3)
    datasets = []
    level, prev = data, (1, 1, 1)
    for i, f in enumerate(pyramid_factors(data.shape[1:], spacing_zyx)):
        step = tuple(a // b for a, b in zip(f, prev))
        if step != (1, 1, 1):
            level = np.stack([bin_mean(ch, step) for ch in level])
        prev = f
        kw = {"chunk_key_encoding": {"name": "v2", "separator": "/"}} if v2 else {}
        if v2:
            from numcodecs import Blosc

            kw["compressors"] = Blosc(cname="zstd", clevel=7, shuffle=Blosc.BITSHUFFLE)
        else:
            kw["compressors"] = zarr.codecs.BloscCodec(
                cname="zstd", clevel=7, shuffle="bitshuffle"
            )
            kw["dimension_names"] = list("tczyx"[1 - t :])
        arr = root.create_array(
            str(i),
            shape=(*[1] * t, *level.shape),
            chunks=(*[1] * t, 1, *(min(128, n) for n in level.shape[1:])),
            dtype="uint16",
            fill_value=0,
            **kw,
        )
        arr[...] = level[None] if time_axis else level
        scale = [s * k for s, k in zip(spacing_zyx, f)]
        shift = [o + s * (k - 1) / 2 for o, s, k in zip(origin_zyx, spacing_zyx, f)]
        datasets.append(
            {
                "path": str(i),
                "coordinateTransformations": [
                    {"type": "scale", "scale": [1.0] * (t + 1) + scale},
                    {"type": "translation", "translation": [0.0] * (t + 1) + shift},
                ],
            }
        )
    multiscales = [
        {
            "name": path.name.split(".")[0],
            "axes": [{"name": "t", "type": "time"}] * t
            + [{"name": "c", "type": "channel"}]
            + [{"name": a, "type": "space", "unit": "micrometer"} for a in "zyx"],
            "datasets": datasets,
            "type": "mean",
        }
    ]
    omero = {
        "channels": [
            {
                "label": c.name,
                "color": c.color,
                "active": True,
                "coefficient": 1.0,
                "inverted": False,
                "family": "linear",
                "window": {
                    "min": 0,
                    "max": 65535,
                    "start": int(np.percentile(level[i], 1)),
                    "end": int(np.percentile(level[i], 99.8)),
                },
            }
            for i, c in enumerate(channels)
        ],
        "rdefs": {"defaultT": 0, "defaultZ": 0, "model": "color"},
    }
    if v2:
        multiscales[0]["version"] = omero["version"] = "0.4"
        root.attrs.update(multiscales=multiscales, omero=omero)
    else:
        root.attrs["ome"] = {
            "version": "0.5",
            "multiscales": multiscales,
            "omero": omero,
        }
    root.attrs["xyz_orientation"] = orientation
    return path


def _add(zf, full, rel, compress):
    """One file with a fixed date, so equal contents give equal archives."""
    info = zipfile.ZipInfo(rel, date_time=(2000, 1, 1, 0, 0, 0))
    info.compress_type = compress
    info.external_attr = 0o644 << 16
    info.file_size = os.path.getsize(full)
    with open(full, "rb") as src, zf.open(info, "w") as dst:
        shutil.copyfileobj(src, dst, 1 << 22)


def write_ozx(zarr_dir, out) -> None:
    """Single-file OME-Zarr (RFC-9): uncompressed zip, the zarr.json files first
    from the root down, and the version in the archive comment."""
    zarr_dir = Path(zarr_dir)
    files = [p.relative_to(zarr_dir).as_posix() for p in zarr_dir.rglob("*") if p.is_file()]
    meta = sorted((f for f in files if f.endswith("zarr.json")), key=lambda f: (f.count("/"), f))
    rest = sorted(f for f in files if not f.endswith("zarr.json"))
    version = json.loads((zarr_dir / "zarr.json").read_text())["attributes"]["ome"]["version"]
    with zipfile.ZipFile(out, "w", zipfile.ZIP_STORED, allowZip64=True) as zf:
        zf.comment = json.dumps(
            {"ome": {"version": version, "zipFile": {"centralDirectory": {"jsonFirst": True}}}}
        ).encode()
        for f in meta + rest:
            _add(zf, zarr_dir / f, f, zipfile.ZIP_STORED)


def zip_folder(folder, out, store_suffixes=()) -> None:
    """Zip of a folder, with the folder's name as the top level. Files that are
    already compressed (zarr chunks, or store_suffixes) are stored."""
    folder = Path(folder)
    with zipfile.ZipFile(out, "w", allowZip64=True, compresslevel=6) as zf:
        for p in sorted(folder.rglob("*")):
            if p.is_file():
                rel = p.relative_to(folder.parent).as_posix()
                stored = ".zarr/" in rel or p.suffix in store_suffixes
                _add(zf, p, rel, zipfile.ZIP_STORED if stored else zipfile.ZIP_DEFLATED)
