# spim-testdata

Makes small lightsheet test datasets from full-size 4x scans, for testing
[SPIMprep](https://github.com/khanlab/SPIMprep),
[SPIMquant](https://github.com/khanlab/SPIMquant) and
[mind-spim-qc](https://github.com/khanlab/mind-spim-qc). Each dataset is the same
sample in every format those tools read.

**Download:** [doi.org/10.5281/zenodo.25588128](https://doi.org/10.5281/zenodo.25588128)
(CC-BY-4.0, 6 GB in total; each file can be downloaded separately).

| dataset | what it is | voxel (x, y, z) | tiles |
|---|---|---|---|
| `spim-crop-3um` | real raw tiles around a row seam (hippocampus, cortex); Abeta, CD31, Iba1 | 3.25 × 3.25 × 5.51 µm | 2 × 3 of 128 × 320 × 217 |
| `spim-brain-26um` | whole brain; Abeta, CD31, YoPro | 26 × 26 × 22 µm | 3 × 3 |
| `spim-brain-13um` | the same brain, finer | 13 × 13 × 11 µm | 3 × 3 |

Each one has four files:

| file | contents | for |
|---|---|---|
| `<name>_tiles.zip` | `tiles/`: Blaze OME-TIFF z-stacks and `measurementInfo.txt`; `dataset.json`; for the brains, `truth/` | SPIMprep, mind-spim-qc raw tiles page |
| `<name>_bids.zip` | BIDS dataset with the stitched volume as OME-Zarr 0.4 (axes c, z, y, x) and its sidecars | SPIMquant |
| `<name>.ozx` | the volume as single-file OME-Zarr 0.5 (axes t, c, z, y, x, as in SPIMprep's output) | mind-spim-qc, SPIMquant |
| `<name>.ims` | the volume as Imaris | mind-spim-qc, SPIMquant |

All volumes and tiles are RPI (`xyz_orientation`). An `.ims` file can't store
that, so give it to tools that ask. `SHA256SUMS` has the checksums.

## What is real and what is not

- **Crop**: camera data of six neighbouring tiles, cropped and averaged 2 × 2 × 2.
  Shading, stage errors and overlaps are the instrument's. The volume is SPIMprep's
  stitching of these tiles, so it is not an independent reference.
- **Brains**: the volume is an averaged, already stitched scan. The tiles were cut
  from it, with known position errors (up to 3 pixels, 1 plane), shading and gains
  per tile, listed in `truth/tiles.json` and `truth/flatfield.tif`. A stitching
  method can be checked against them. Positions are recovered up to a shift common
  to all tiles, and tile `[00 x 00]` has almost no tissue, so SPIMprep leaves it at
  its stage position.
- **Metadata**: sizes, pixel sizes, stage positions, overlaps and file references
  in the OME-XML and `measurementInfo.txt` describe the files as they are here.
  Laser, light sheet and camera settings are those of the original scan (crop), or
  left out where they are not known (brains). File names, titles and UUIDs are new,
  and the manufacturer's calibration tables are removed. Subject labels are new too,
  and nothing about the animals is included beyond the species.

## Use

```bash
unzip spim-crop-3um_tiles.zip
spimprep run spim-crop-3um_tiles/tiles crop.ome.zarr --channels Abeta CD31 Iba1 --binning 1

unzip spim-brain-26um_bids.zip
spimquant spim-brain-26um_bids out participant --registration-level 0 --atlas-segs roi198 \
  --seg_method Abeta=dog+s30r3k20 --cores 32 --gpu yes
```

That takes about 25 minutes with 32 cores and a GPU. SPIMquant's default plaque model
needs about 4 µm voxels, and global thresholds (`gmm`, `otsu`) select large parts of the
background at 26 µm. The local-contrast method above finds about 3600 objects, some of
them along the brain surface. The results are for testing the software, not for
measuring plaques.

`--binning 1` (2 for the 13 µm brain) because the overlaps are only 40–96 pixels.

## Build

```bash
pip install -e .
spim-testdata tiles recipes/crop.yaml BLAZE_FOLDER work/crop
spimprep run work/crop/tiles work/crop/stitched.ome.zarr --channels Abeta CD31 Iba1 --binning 1
spim-testdata stitched recipes/crop.yaml work/crop/stitched.ome.zarr work/crop
spim-testdata pack recipes/crop.yaml work/crop dist

spim-testdata tiles recipes/brain-26um.yaml STITCHED.ims work/brain-26um
spim-testdata pack recipes/brain-26um.yaml work/brain-26um dist
spim-testdata checksums dist
```

For another scan, copy a recipe. The TIFFs have the byte layout of the acquisition
software, which the fast readers depend on. The build stops if the source scan's
name or title is still in a header.

`checks/verify.py` compares SPIMprep's result with `truth/`.
