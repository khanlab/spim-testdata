"""BIDS dataset with the stitched volume, as SPIMquant reads it."""

from __future__ import annotations

import json
import shutil
from pathlib import Path


def write_bids(recipe: dict, out: Path, dest: Path, link=shutil.copyfile) -> Path:
    b = recipe["bids"]
    sub, name = b["subject"], recipe["name"]
    record = json.loads((out / "dataset.json").read_text())
    micr = dest / f"sub-{sub}" / "micr"
    micr.mkdir(parents=True)
    stem = f"sub-{sub}_sample-brain_acq-{b['acq']}_SPIM"
    shutil.copytree(
        out / f"{name}.ome.zarr", micr / f"{stem}.ome.zarr", copy_function=link
    )
    vox = record["volume"]["voxel_um_zyx"]

    def dump(path, obj):
        path.write_text(json.dumps(obj, indent=2) + "\n")

    dump(
        micr / f"{stem}.json",
        {
            "PixelSize": [round(v / 1000, 8) for v in vox[::-1]],
            "PixelSizeUnits": "mm",
            "OrientationStringXYZ": recipe["orientation"],
            "SampleStaining": [c["name"] for c in recipe["channels"]],
            "Manufacturer": "Miltenyi Biotec",
            "ManufacturersModelName": "UltraMicroscope Blaze II",
            "InstitutionName": "Western University",
            "BodyPart": "BRAIN",
            "SampleEnvironment": "ex vivo",
            "Magnification": 4,
            "NumericalAperture": 0.1,
            "ImageAcquisitionProtocol": recipe["description"],
        },
    )
    dump(
        dest / "dataset_description.json",
        {
            "Name": name,
            "BIDSVersion": "1.9.0",
            "DatasetType": "raw",
            "License": "CC-BY-4.0",
            "Authors": recipe["authors"],
            "GeneratedBy": [
                {
                    "Name": "spim-testdata",
                    "CodeURL": "https://github.com/khanlab/spim-testdata",
                }
            ],
        },
    )
    (dest / "README").write_text(f"{name}\n\n{recipe['description']}\n")
    (dest / "participants.tsv").write_text(
        f"participant_id\tspecies\nsub-{sub}\tmus musculus\n"
    )
    (dest / "samples.tsv").write_text(
        f"sample_id\tparticipant_id\tsample_type\nsample-brain\tsub-{sub}\ttissue\n"
    )
    dump(
        dest / "samples.json",
        {"sample_type": {"Description": "ENCODE biosample type"}},
    )
    return dest
