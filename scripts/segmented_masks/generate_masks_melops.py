import argparse
import json
import random
import time
from pathlib import Path

import numpy as np
import pycocotools.mask as mask_coco
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from transformers import Sam3Model, Sam3Processor

MODEL = "facebook/sam3"
REVISION = "3c879f39826c281e95690f02c7821c4de09afae7"
PROMPT = "fish"
CONFIDENCE_THRESHOLD = 0.3
MASK_THRESHOLD = 0.5


def pad_to_square(image: Image.Image) -> tuple[Image.Image, int, int]:
    w, h = image.size
    pixels = np.asarray(image)
    border = np.concatenate([pixels[:5].reshape(-1, 3), pixels[-5:].reshape(-1, 3)])
    color = tuple(int(value) for value in np.median(border, axis=0))
    side = max(w, h)
    x = (side - w) // 2
    y = (side - h) // 2
    padded = Image.new("RGB", (side, side), color)
    padded.paste(image, (x, y))
    return padded, x, y


class BodyCrops(Dataset):
    def __init__(self, root: Path, paths: list[str], processor: Sam3Processor, padding: str) -> None:
        self.root = root
        self.paths = paths
        self.processor = processor
        self.padding = padding

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, idx: int) -> dict:
        image = Image.open(self.root / self.paths[idx]).convert("RGB")
        w, h = image.size
        x, y = 0, 0
        if self.padding == "square":
            image, x, y = pad_to_square(image)
        inputs = self.processor(images=image, text=PROMPT, return_tensors="pt")
        return {
            "path": self.paths[idx],
            "crop": (x, y, w, h),
            "input_size": image.size,
            "inputs": inputs,
        }


def select_mask(result: dict, crop: tuple[int, int, int, int]) -> tuple[np.ndarray, float] | None:
    x, y, w, h = crop
    center_x = x + w / 2
    center_y = y + h / 2
    boxes = result["boxes"]
    central = (boxes[:, 0] <= center_x) & (center_x < boxes[:, 2])
    central &= (boxes[:, 1] <= center_y) & (center_y < boxes[:, 3])
    if not central.any():
        return None
    masks = result["masks"][central].bool()[:, y : y + h, x : x + w]
    scores = result["scores"][central]
    areas = masks.flatten(1).sum(1)
    best = max(range(len(areas)), key=lambda i: (areas[i].item(), scores[i].item()))
    if areas[best] == 0:
        return None
    return masks[best].cpu().numpy(), scores[best].item()


def make_record(path: str, crop: tuple[int, int, int, int], result: dict) -> dict:
    _, _, w, h = crop
    record = {
        "path": path,
        "size_wh": [w, h],
        "candidates": len(result["scores"]),
        "confidence": None,
        "area": 0,
        "segmentation": None,
    }
    selected = select_mask(result, crop)
    if selected is not None:
        mask, confidence = selected
        rle = mask_coco.encode(np.asfortranarray(mask.astype(np.uint8)))
        record["confidence"] = confidence
        record["area"] = int(mask.sum())
        record["segmentation"] = {"size": rle["size"], "counts": rle["counts"].decode("ascii")}
    return record


def read_finished(output: Path) -> set[str]:
    if not output.exists():
        return set()
    lines = []
    paths = set()
    for line in output.read_text().splitlines():
        try:
            paths.add(json.loads(line)["path"])
        except json.JSONDecodeError:
            continue
        lines.append(line + "\n")
    output.write_text("".join(lines))
    return paths


def find_images(root: Path, limit: int | None) -> list[str]:
    images = sorted((root / "Melops_body").rglob("*.jpg"))
    if limit is not None:
        images = random.Random(0).sample(images, limit)
    return [str(image.relative_to(root)) for image in images]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=Path("/data/wildlife_datasets/data/Melops"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--padding", choices=["square", "none"], default="square")
    parser.add_argument("--limit", type=int, help="Use only a random sample of the images.")
    parser.add_argument("--num-workers", type=int, default=8)
    args = parser.parse_args()

    finished = read_finished(args.output)
    paths = [path for path in find_images(args.root, args.limit) if path not in finished]
    print(f"{len(finished)} finished, {len(paths)} remaining", flush=True)

    processor = Sam3Processor.from_pretrained(MODEL, revision=REVISION)
    model = Sam3Model.from_pretrained(MODEL, revision=REVISION, dtype=torch.float32)
    model = model.to("cuda").eval()

    dataset = BodyCrops(args.root, paths, processor, args.padding)
    loader = DataLoader(dataset, batch_size=None, num_workers=args.num_workers)
    start = time.time()
    with open(args.output, "a") as file, torch.inference_mode():
        for i, item in enumerate(loader, start=1):
            outputs = model(**item["inputs"].to("cuda"))
            width, height = item["input_size"]
            result = processor.post_process_instance_segmentation(
                outputs,
                threshold=CONFIDENCE_THRESHOLD,
                mask_threshold=MASK_THRESHOLD,
                target_sizes=[(height, width)],
            )[0]
            record = make_record(item["path"], item["crop"], result)
            file.write(json.dumps(record) + "\n")
            if i % 50 == 0 or i == len(paths):
                file.flush()
                speed = i / (time.time() - start)
                remaining = (len(paths) - i) / speed / 60
                print(f"{i}/{len(paths)}, {speed:.1f} images/s, {remaining:.0f} min remaining", flush=True)


if __name__ == "__main__":
    main()
