import argparse
import gzip
import json
import os
from concurrent.futures import ThreadPoolExecutor
from functools import partial

import cv2
import numpy as np
import pandas as pd
from PIL import Image
from pycocotools import mask as mask_utils
from tqdm import tqdm

from wildlife_datasets.datasets import BalearicLizard, BirdIndividualID, SealID, WildlifeDataset

PROCEDURE = "segmented-image-v1"
MIN_SCORE = 0.7
GOOD_SCORE = 0.99
MIN_BACKGROUND = 0.05
ROTATIONS = [None, cv2.ROTATE_90_CLOCKWISE, cv2.ROTATE_90_COUNTERCLOCKWISE]
BLACK = 40
BRIGHTER = 25

DATASETS = {
    "SealID": (SealID, [("source_", "segmented_")], ""),
    "BirdIndividualID": (
        BirdIndividualID,
        [("Original_pictures", "Cropped_pictures"), ("IndividualID", "IndividuaID"), ("zebra_finches", "zebra_finch")],
        "",
    ),
    "BalearicLizard": (BalearicLizard, [("images", "images-segmented")], ".png"),
}


def segmented_path(path: str, replacements: list[tuple[str, str]], suffix: str) -> str:
    for old, new in replacements:
        path = path.replace(old, new, 1)
    if suffix:
        path = os.path.splitext(path)[0] + suffix
    return path


def gray(image: np.ndarray) -> np.ndarray:
    return cv2.cvtColor(image[:, :, :3], cv2.COLOR_RGB2GRAY)


def clean(mask: np.ndarray) -> np.ndarray:
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    mask = cv2.morphologyEx(mask.astype(np.uint8), cv2.MORPH_OPEN, kernel)
    n, labels, stats, _ = cv2.connectedComponentsWithStats(mask)
    if n > 1:
        mask = (labels == 1 + np.argmax(stats[1:, cv2.CC_STAT_AREA])).astype(np.uint8)
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    filled = np.zeros_like(mask)
    cv2.drawContours(filled, contours, -1, 1, thickness=cv2.FILLED)
    return filled.astype(bool)


def crop_mask(crop: np.ndarray) -> np.ndarray:
    if crop.shape[2] == 4:
        return crop[:, :, 3] > 127
    return crop.max(axis=2) > BLACK


def has_background(crop: np.ndarray) -> bool:
    if crop.shape[2] == 4:
        return bool((crop[:, :, 3] <= 127).any())
    return (crop.max(axis=2) <= 5).mean() >= MIN_BACKGROUND


def best_match(image: np.ndarray, template: np.ndarray, weight: np.ndarray) -> tuple[tuple[int, int], float]:
    result = cv2.matchTemplate(image, template, cv2.TM_CCOEFF_NORMED, mask=weight)
    result = np.nan_to_num(result, nan=-1, posinf=-1, neginf=-1)
    _, score, _, location = cv2.minMaxLoc(result)
    return location, score


def locate(
    original: np.ndarray, crop: np.ndarray, mask: np.ndarray, min_size: int = 100, margin: int = 12
) -> tuple[int, int, float]:
    if original.shape[:2] == crop.shape[:2]:
        return 0, 0, 1.0
    image = gray(original)
    template = gray(crop)
    weight = mask.astype(np.uint8)
    if template.shape[0] > image.shape[0] or template.shape[1] > image.shape[1]:
        return 0, 0, 0.0

    scale = min(1.0, max(0.25, min_size / min(template.shape)))
    small_image = cv2.resize(image, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    small_template = cv2.resize(template, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    small_weight = cv2.resize(weight, small_template.shape[::-1], interpolation=cv2.INTER_NEAREST)
    (x, y), _ = best_match(small_image, small_template, small_weight)

    x0 = max(round(x / scale) - margin, 0)
    y0 = max(round(y / scale) - margin, 0)
    height, width = template.shape
    window = image[y0 : y0 + height + 2 * margin, x0 : x0 + width + 2 * margin]
    (dx, dy), score = best_match(window, template, weight)
    return x0 + dx, y0 + dy, score


def source_mask(original: np.ndarray, crop: np.ndarray, mask: np.ndarray, x: int, y: int) -> np.ndarray:
    height, width = original.shape[:2]
    crop_height, crop_width = mask.shape
    placed = np.zeros((height, width), dtype=bool)
    placed[y : y + crop_height, x : x + crop_width] = mask[: height - y, : width - x]
    if crop.shape[2] == 4:
        return placed

    segmented = np.zeros_like(original)
    segmented[y : y + crop_height, x : x + crop_width] = crop[: height - y, : width - x]
    support = (segmented.max(axis=2) > 0).astype(np.uint8)
    support = cv2.dilate(support, np.ones((5, 5), np.uint8)) > 0
    black = segmented.max(axis=2) <= BLACK
    brighter = gray(original).astype(np.int16) - gray(segmented).astype(np.int16) > BRIGHTER
    return clean(support & ~(black & brighter))


def process(dataset: WildlifeDataset, idx: int, path_segmented: str) -> tuple[dict, dict]:
    image_id = str(dataset.df["image_id"].iloc[idx])
    path = dataset.df["path"].iloc[idx].replace(os.path.sep, "/")

    original = np.asarray(dataset.get_image(idx).convert("RGB"))
    crop = None
    if os.path.exists(path_segmented):
        # WildlifeDataset would remove the alpha channel, which contains the mask.
        image = Image.open(path_segmented)
        mode = "RGBA" if image.has_transparency_data else "RGB"
        crop = np.asarray(image.convert(mode))
    height, width = original.shape[:2]

    mask = None
    score = None
    status = "no_segmented_image"
    if crop is not None and not has_background(crop):
        status = "not_segmented"
    elif crop is not None:
        best = None
        for rotation in ROTATIONS:
            rotated = crop if rotation is None else cv2.rotate(crop, rotation)
            rotated_mask = crop_mask(rotated)
            x, y, score = locate(original, rotated, rotated_mask)
            if best is None or score > best[0]:
                best = (score, x, y, rotated, rotated_mask)
            if score >= GOOD_SCORE:
                break
        score, x, y, crop, cmask = best
        status = "no_match"
        if score >= MIN_SCORE:
            mask = source_mask(original, crop, cmask, x, y)
            status = "accepted" if mask.any() else "empty_mask"
    accepted = status == "accepted"

    rle = None
    area = 0
    bbox = None
    if accepted:
        rle = mask_utils.encode(np.asfortranarray(mask.astype(np.uint8)))
        area = int(mask_utils.area(rle))
        bbox = mask_utils.toBbox(rle).tolist()
        rle["counts"] = rle["counts"].decode("ascii")

    annotation = {
        "annotation_id": image_id,
        "area": area,
        "bbox": bbox,
        "present": accepted,
        "segmentation": rle,
    }
    metadata = {
        "annotation_id": image_id,
        "image_id": image_id,
        "accepted": accepted,
        "status": status,
        "source_image": path,
        "source_size_wh": [width, height],
        "source_crop_xyxy": None,
        "source_transform": "resize_full_dataset_image",
        "input_size_wh": [width, height],
        "match_score": score,
        "mask_area": area,
    }
    return annotation, metadata


def main(dataset_name: str, root: str, output: str, workers: int) -> None:
    dataset_cls, replacements, suffix = DATASETS[dataset_name]
    dataset = dataset_cls(root, check_files=False)
    paths_segmented = [os.path.join(root, segmented_path(path, replacements, suffix)) for path in dataset.df["path"]]

    with ThreadPoolExecutor(max_workers=workers) as executor:
        mapped = executor.map(partial(process, dataset), range(len(dataset)), paths_segmented)
        results = list(tqdm(mapped, total=len(dataset)))

    annotations = []
    for i, (annotation, _) in enumerate(results):
        annotations.append({"id": i, **annotation})
    metadata = pd.DataFrame([row for _, row in results])

    payload = {
        "format": "cfr-mask-rle-v1",
        "procedure_version": PROCEDURE,
        "coordinate_frame": "full source image, shape [height, width]",
        "mask_semantics": "mask derived from the segmented images of the dataset; null means rejected or missing",
        "annotations": annotations,
    }
    os.makedirs(output, exist_ok=True)
    with gzip.open(os.path.join(output, "masks.json.gz"), "wt", encoding="utf-8") as file:
        json.dump(payload, file)
    metadata.to_parquet(os.path.join(output, "metadata.parquet"), index=False)
    print(metadata["status"].value_counts().to_string())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Generate masks from the segmented images shipped with a dataset.")
    parser.add_argument("--dataset", required=True, choices=list(DATASETS))
    parser.add_argument("--root", required=True, help="Dataset root with the original images.")
    parser.add_argument("--output", required=True, help="Folder for masks.json.gz and metadata.parquet.")
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    main(args.dataset, args.root, args.output, args.workers)
