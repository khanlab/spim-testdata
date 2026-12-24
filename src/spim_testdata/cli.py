"""spim-testdata tiles|stitched|pack|checksums"""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

import yaml

from . import build


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(prog="spim-testdata", description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser(
        "tiles", help="Blaze tiles from the source scan (retile: the volumes as well)"
    )
    p.add_argument("recipe")
    p.add_argument("source", help="Blaze tile folder (crop) or stitched .ims (retile)")
    p.add_argument("out")
    p = sub.add_parser("stitched", help="crop: volumes from SPIMprep's OME-Zarr")
    p.add_argument("recipe")
    p.add_argument("stitched")
    p.add_argument("out")
    p = sub.add_parser("pack", help="files to share")
    p.add_argument("recipe")
    p.add_argument("out")
    p.add_argument("dest")
    p = sub.add_parser("checksums", help="SHA256SUMS of a folder with packed files")
    p.add_argument("dest")
    a = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s")
    if a.cmd == "checksums":
        return build.checksums(Path(a.dest))
    recipe = yaml.safe_load(Path(a.recipe).read_text())
    out = Path(a.out)
    if a.cmd == "tiles":
        out.mkdir(parents=True, exist_ok=True)
        fn = build.build_crop if "crop" in recipe else build.build_retile
        build.finish(recipe, out, fn(recipe, Path(a.source), out))
    elif a.cmd == "stitched":
        record = json.loads((out / "dataset.json").read_text())
        record.update(build.add_stitched(recipe, out, Path(a.stitched)))
        (out / "dataset.json").write_text(json.dumps(record, indent=1) + "\n")
    else:
        for f in build.pack(recipe, out, Path(a.dest)):
            print(f"{f.stat().st_size / 1e6:9.1f} MB  {f.name}")


if __name__ == "__main__":
    main()
