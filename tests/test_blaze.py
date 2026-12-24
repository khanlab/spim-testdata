import json
import re

import numpy as np
import pytest
import tifffile
import yaml

from spim_testdata import blaze, build, volume

CH = [
    blaze.Channel("Abeta", 640, 680),
    blaze.Channel("CD31", 561, 620),
]


def grid(**kw):
    d = dict(
        n_rows=2, n_cols=3, tile_zyx=(6, 40, 30), spacing_zyx=(5.5, 3.25, 3.25),
        overlap_yx=(10, 6), stage_x0=-1000.0, stage_y0=-200.0, z_start=100.0,
    )
    return blaze.Grid(**{**d, **kw})


def test_stack_layout(tmp_path):
    data = np.random.default_rng(0).integers(0, 65535, (5, 301, 217), dtype=np.uint16)
    p = tmp_path / "a.tif"
    blaze.write_stack(p, data, 'x SizeZ="5" y', "2026:01:01 00:00:00")
    with tifffile.TiffFile(p, _multifile=False) as tf:
        assert np.array_equal(np.stack([q.asarray() for q in tf.pages]), data)
        d = np.diff([q.dataoffsets[0] for q in tf.pages])
        assert len(set(d)) == 1
        assert tf.pages[0].offset > tf.pages[-1].offset  # first IFD at the end
        assert tf.pages[0].description == 'x SizeZ="5" y'
    assert np.array_equal(blaze.Stack(p).read(1, 4), data[1:4])


def test_folder_read_by_spimprep(tmp_path):
    from spimprep_core.io.blaze import read_blaze_layout
    from spimprep_core.io.blaze_tif import BlazeTiff

    g = grid()
    rng = np.random.default_rng(1)
    tiles = {
        (r, k, c): rng.integers(0, 4000, g.tile_zyx, dtype=np.uint16)
        for r in range(2) for k in range(3) for c in range(2)
    }
    blaze.write_folder(
        tmp_path, g, CH, "pre fix", "title", "2026-01-01T00:00:00",
        lambda r, k, c: tiles[r, k, c],
    )
    lay = read_blaze_layout(tmp_path)
    assert lay.shape_zyx == [6, 40, 30]
    assert lay.spacing_um_zyx == [5.5, 3.25, 3.25]
    for t in lay.tiles:
        r, k = map(int, t.grid)
        x, y = g.stage_xy(r, k)
        assert np.allclose(t.origin_um, [0, -y, x], atol=0.01)
        for c, f in enumerate(t.files):
            got = BlazeTiff(str(tmp_path / f)).read(0, 6)
            assert np.array_equal(got, tiles[r, k, c])
    # rows go up in world y
    assert lay.tiles[3].origin_um[1] - lay.tiles[0].origin_um[1] == pytest.approx(97.5)
    # measurementInfo.txt and the OME-XML agree
    info = blaze.MeasurementInfo.read(tmp_path / blaze.MEASUREMENT_INFO)
    assert info.number("xyz-Table", "Y", "End pos") == -200
    assert info.get("Image sizes", "Blaze X") == "30 pixel"
    xml = blaze.read_description(next(tmp_path.glob("*01 x 02]_C01*")))
    assert xml.count("Blaze[01 x 02]_C01") == 3  # UUID, TileConfiguration, index
    assert "[01 x 02]_C01.ome.tif?1,2,1/" in xml
    assert re.search(r'ExcitationWL="561"', xml)


def test_source_names():
    xml = (
        '<Dataset ID="1" Name="260101_Batch"/><UUID FileName="10-00-00_a mouse_Blaze['
        '00 x 00]_C00.ome.tif"/><prop fname="Label" nTy="5" Value="Someone 4X"/>'
    )
    assert blaze.source_names(xml) == {
        "260101_Batch", "10-00-00_a mouse", "a mouse", "Someone 4X",
    }


def test_missing_property_is_an_error():
    with pytest.raises(ValueError):
        blaze._set_props("<a/>", {"xyz-Table XRes": 1})


def test_pyramid_and_zarr(tmp_path):
    import zarr

    data = np.arange(2 * 20 * 300 * 200, dtype=np.uint32).reshape(2, 20, 300, 200)
    data = (data % 60000).astype(np.uint16)
    f = volume.pyramid_factors(data.shape[1:], (10, 2.5, 2.5))
    assert f[:3] == [(1, 1, 1), (1, 2, 2), (1, 4, 4)] or f[1] == (1, 2, 2)
    for ngff, t in (("0.4", False), ("0.5", True), ("0.4", True)):
        p = volume.write_ome_zarr(
            tmp_path / f"a{ngff}.ome.zarr", data, (10, 2.5, 2.5), (0, 1, 2), CH, "RPI", ngff, t
        )
        g = zarr.open_group(str(p), mode="r")
        assert np.array_equal(g["0"][0] if t else g["0"][:], data)
        at = dict(g.attrs).get("ome", dict(g.attrs))
        axes = "".join(a["name"] for a in at["multiscales"][0]["axes"])
        assert axes == ("tczyx" if t else "czyx")
        ds = at["multiscales"][0]["datasets"][1]["coordinateTransformations"]
        assert ds[0]["scale"][-3:] == [10, 5, 5]
        assert ds[1]["translation"][-3:] == [0, 2.25, 3.25]


def test_recipes(tmp_path):
    from pathlib import Path

    for r in (Path(__file__).parent.parent / "recipes").glob("*.yaml"):
        d = yaml.safe_load(r.read_text())
        assert build.load_channels(d)
        assert len(d["bids"]["subject"]) and d["name"].startswith("spim-")


def _write_ims(path, vol, spacing):
    import h5py

    from spimprep_core.io.imaris import zarr_to_ims

    z = volume.write_ome_zarr(path.with_suffix(".ome.zarr"), vol, spacing, (0, 0, 0), CH, "RAI")
    zarr_to_ims(str(z), str(path), n_workers=1, n_threads=1)
    with h5py.File(path, "r") as f:
        assert "DataSet/ResolutionLevel 1" in f


def test_retile(tmp_path):
    rng = np.random.default_rng(2)
    vol = rng.integers(100, 5000, (2, 34, 300, 260), dtype=np.uint16)
    _write_ims(tmp_path / "s.ims", vol, (4.0, 2.0, 2.0))
    recipe = yaml.safe_load(
        """
        {name: spim-t, title: t, prefix: p, created: "2026-01-01T00:00:00",
         description: d, derived_from: x, authors: [a], orientation: RPI,
         channels: [{name: Abeta, excitation: 640, emission: 680},
                    {name: CD31, excitation: 561, emission: 620}],
         retile: {level: 0, bin: [1, 2, 2], flip: [y], grid: [2, 2], overlap: [30, 30],
                  jitter: [1, 2, 2], shading: 0.2, gain: 0.1, seed: 3},
         bids: {subject: T, acq: t}}
        """
    )
    out = tmp_path / "out"
    out.mkdir()
    build.finish(recipe, out, build.build_retile(recipe, tmp_path / "s.ims", out))
    truth = json.loads((out / "truth/tiles.json").read_text())["tiles"]
    flat = tifffile.imread(out / "truth/flatfield.tif")
    import zarr

    ref = zarr.open_group(str(out / "spim-t.ome.zarr"), mode="r")["0"][:]
    assert np.array_equal(
        ref[:, :, 5, 5], volume.bin_mean(vol, (1, 2, 2))[:, 1:-1, ::-1][:, :, 7, 7]
    )
    _, files = blaze.scan_folder(out / "tiles")
    rec = json.loads((out / "dataset.json").read_text())["tiles"]
    ny, nx = rec["shape_zyx"][1:]
    # tile [01 x 01] is the reference at its stage position plus the known offset
    t = truth[3]
    dz, dy, dx = t["offset_px_zyx"]
    y, x = ny - 30 + dy, nx - 30 + dx
    got = blaze.Stack(files[1, 1, 1]).read(2, 5)[:, 5:-5, 5:-5]
    want = ref[1, 2 + dz : 5 + dz, y : y + ny, x : x + nx] * (flat * t["gain"])
    assert np.abs(got - want[:, 5:-5, 5:-5]).max() <= 0.51
    made = build.pack(recipe, out, tmp_path / "dist")
    assert all(m.stat().st_size for m in made) and len(made) == 4
    build.checksums(tmp_path / "dist")
