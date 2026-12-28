# Masks from segmented images

Creates segmentation masks for datasets that ship segmented images next to the original ones:

| Dataset | Original images | Segmented images |
|---|---|---|
| `SealID` | `full images/source_*` | `full images/segmented_*` |
| `BirdIndividualID` | `Original_pictures` | `Cropped_pictures` |
| `BalearicLizard` | `images` | `images-segmented` (PNG with alpha) |

The masks replace the former `SealIDSegmented`, `BirdIndividualIDSegmented` and `BalearicLizardSegmented` datasets and are loaded via `masks_url`.

## Method

Runs on CPU only, with OpenCV.

1. Place the segmented image in the original image by template matching. The segmented image is also tried rotated by 90° in both directions, because some lizard crops are rotated.
2. Derive the mask:
   - **RGBA:** from the alpha channel.
   - **RGB:** a pixel is background if it is near-black in the segmented image and noticeably brighter in the original.
3. Clean the mask: opening, then keep the largest component and fill its holes.

An image gets no mask (`accepted=False`) if:
- the segmented image is missing,
- it has no background,
- the match score is below `MIN_SCORE = 0.7`,
- or the resulting mask is empty.

## Output

One folder per dataset in the `cfr-mask-rle-v1` format (same as `imageomics/cfr-wildlife-masks`):

- `masks.json.gz`: COCO RLE masks in the full original image frame.
- `metadata.parquet`: one row per image with `status`, `accepted`, `match_score`, `mask_area` and the source image path.

## Usage

```bash
nohup bash scripts/segmented_masks/run.sh > masks_run.log 2>&1 &
```

- Run it in an environment with `wildlife-datasets` dependencies, `opencv-python` and `pycocotools`.
- Optional environment variables:
  - `DATA`: folder with the datasets, default `/data/wildlife_datasets/data`.
  - `OUTPUT`: output folder, default `masks`.
  - `WORKERS`: number of processes, default 8. Each uses one OpenCV thread.
- Logs go to `$OUTPUT/logs`.

## Results

| Dataset | Images | With mask | Match score (median / min) |
|---|---|---|---|
| `SealID` | 2080 | 2080 (100%) | 1.000 / 1.000 |
| `BirdIndividualID` | 52434 | 52132 (99.4%) | 0.999 / 0.701 |
| `BalearicLizard` | 4619 | 4619 (100%) | 1.000 / 0.980 |

- `SealID`: the segmented images have the same size as the originals, so placement is exact.
- `BalearicLizard`: some segmented images are rotated by 90° compared to the originals; they are matched after rotation.
- `BirdIndividualID`: 302 images have no mask.
  - 300 `no_match` (252 sociable weavers, 48 zebra finches): the crop does not match the original image, typically because it was cut from a neighbouring frame of the same burst or from a resized copy.
  - 2 `not_segmented`: the crop has no black background.

## Melops

`Melops` does not ship segmented images. Its masks of the whole fish are predicted by SAM3 (`facebook/sam3`) with the prompt "fish". From the predictions containing the image centre, the largest one is kept.

```bash
python scripts/segmented_masks/generate_masks_melops.py --root PATH_TO_DATASETS/Melops --output masks.jsonl
python scripts/segmented_masks/convert_masks_melops.py --input masks.jsonl --output masks/Melops
```
