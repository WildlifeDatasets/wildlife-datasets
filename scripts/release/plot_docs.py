import argparse
import json
import math
import os
import shutil

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image

from wildlife_datasets import datasets, preparation, splits
from wildlife_datasets.datasets.core.dataset_image import apply_view


def save(file: str) -> None:
    plt.savefig(file, bbox_inches="tight", dpi=150)
    plt.close()


def plot_images(
    images: list[Image.Image],
    titles: list[str],
    n_cols: int,
    title_size: int = 11,
    tile_width: float = 3,
) -> None:
    n_rows = math.ceil(len(images) / n_cols)
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(tile_width * n_cols, 2.6 * n_rows))
    axes = np.array(axes).flatten()
    for ax in axes:
        ax.axis("off")
    for ax, image, title in zip(axes, images, titles):
        ax.imshow(image)
        ax.set_title(title, fontsize=title_size)
    fig.tight_layout()


def first_with_mask(dataset: datasets.WildlifeDataset) -> int:
    for i in range(len(dataset)):
        if dataset.has_mask(i):
            return i
    raise ValueError("No image with a mask.")


def plot_views(root_data: str, output: str, idx: int) -> None:
    dataset = datasets.SeaTurtleID2022(f"{root_data}/SeaTurtleID2022")
    item = dataset.load_item(idx)
    views = [None, "foreground", "background", "silhouette", "bbox", "foreground_crop", "background_crop", "auto"]
    images = []
    titles = []
    for view in views:
        images.append(apply_view(item, view).image)
        titles.append("no view" if view is None else f'"{view}"')
    plot_images(images, titles, n_cols=4, title_size=16)
    save(f"{output}/views.png")


def plot_masks(root_data: str, output: str) -> None:
    dataset = datasets.NyalaData(f"{root_data}/NyalaData")
    item = dataset.load_item(first_with_mask(dataset))
    images = [
        item.image,
        Image.fromarray(item.mask),
        item.foreground().image,
        item.background().image,
        item.silhouette().image,
    ]
    titles = ["image", "mask", "foreground()", "background()", "silhouette()"]
    plot_images(images, titles, n_cols=5, title_size=16, tile_width=2.3)
    save(f"{output}/masks.png")


def export_mask_samples(root_data: str, output: str, output_csv: str, n_images: int, size: int) -> None:
    dataset = datasets.NyalaData(f"{root_data}/NyalaData")
    root = f"{output}/NyalaData"
    rows = []
    for idx in range(n_images):
        item = dataset.load_item(idx)
        row = dataset.metadata.iloc[idx].drop("mask_id").to_dict()
        image = item.image.copy()
        image.thumbnail((size, size))
        mask = Image.fromarray(item.mask).convert("L").resize(image.size, Image.NEAREST)
        path_mask = f"masks/{row['image_id']}.png"
        os.makedirs(os.path.dirname(f"{root}/{row['path']}"), exist_ok=True)
        os.makedirs(f"{root}/masks", exist_ok=True)
        image.save(f"{root}/{row['path']}", quality=90)
        mask.save(f"{root}/{path_mask}")
        row["segmentation"] = path_mask
        rows.append(row)
    pd.DataFrame(rows).to_csv(output_csv, index=False)


def export_inpainting(output: str, input_csv: str) -> None:
    df = pd.read_csv(input_csv)
    dataset = datasets.NyalaData(f"{output}/NyalaData", df)
    fill = preparation.MoebiusBackgroundFill(num_inference_steps=10)
    background = fill(dataset[0], seed=42)
    background.save(f"{output}/inpainting.jpg", quality=90)


def plot_keypoints(root_data: str, output: str, idx: int) -> None:
    dataset = datasets.CZoo(f"{root_data}/CZoo")
    fig = dataset.plot_keypoints(idx, show_names=False, color="yellow")
    fig.set_size_inches(4, 4)
    save(f"{output}/keypoints.png")


def export_keypoint_samples(root_data: str, output: str, output_csv: str, n_images: int) -> None:
    dataset = datasets.CZoo(f"{root_data}/CZoo")
    root = f"{output}/CZoo"
    rows = []
    for idx in range(n_images):
        row = dataset.metadata.iloc[idx].drop("mask_id").to_dict()
        os.makedirs(os.path.dirname(f"{root}/{row['path']}"), exist_ok=True)
        shutil.copy(f"{dataset.root}/{row['path']}", f"{root}/{row['path']}")
        keypoints = {name: [float(x), float(y)] for name, (x, y) in row["keypoints"].items()}
        row["keypoints"] = json.dumps(keypoints)
        rows.append(row)
    pd.DataFrame(rows).to_csv(output_csv, index=False)


def export_creating_examples(root_data: str, output: str) -> None:
    dataset = datasets.MacaqueFaces(f"{root_data}/MacaqueFaces")
    df = dataset.metadata
    rows = []
    for identity in ["Dan", "Judd"]:
        images = df[df["identity"] == identity].sort_values("date")
        for _, row in images.iloc[[0, -1]].iterrows():
            path = f"{identity}/{row['date']}.jpg"
            os.makedirs(f"{output}/photos/{identity}", exist_ok=True)
            shutil.copy(f"{dataset.root}/{row['path']}", f"{output}/photos/{path}")
            rows.append({"image_id": f"photo-{len(rows) + 1:03d}", "identity": identity, "path": path})
    pd.DataFrame(rows).to_csv(f"{output}/photos/metadata.csv", index=False)


def center_square(image: Image.Image, size: int, cx: float = 0.5) -> Image.Image:
    side = min(image.size)
    x0 = int(cx * image.width - side / 2)
    x0 = max(0, min(image.width - side, x0))
    y0 = (image.height - side) // 2
    return image.crop((x0, y0, x0 + side, y0 + side)).resize((size, size), Image.LANCZOS)


def plot_mosaic(root_data: str, output: str) -> None:
    choices = [
        (datasets.SeaTurtleID2022, "bbox", 1258, "sea turtles", 0.5),
        (datasets.ATRW, None, 2290, "tigers", 0.0),
        (datasets.IPanda50, None, 5617, "giant pandas", 0.5),
        (datasets.LeopardID2022, "bbox", 2750, "leopards", 0.4),
        (datasets.NyalaData, None, 889, "nyalas", 0.5),
        (datasets.CZoo, None, 1224, "chimpanzees", 0.5),
        (datasets.WhaleSharkID, "bbox", 6301, "whale sharks", 0.5),
        (datasets.Giraffes, None, 1277, "giraffes", 0.5),
    ]
    images = []
    titles = []
    for dataset_class, view, idx, title, cx in choices:
        dataset = dataset_class(f"{root_data}/{dataset_class.display_name()}", view=view)
        images.append(center_square(dataset[idx].image, 400, cx))
        titles.append(title)
    plot_images(images, titles, n_cols=4, title_size=16, tile_width=2.6)
    plt.gcf().text(0.5, -0.03, "... and many more", ha="center", va="top", fontsize=22, style="italic")
    plt.savefig(f"{output}/mosaic.jpg", bbox_inches="tight", dpi=110, pil_kwargs={"quality": 85})
    plt.close()


def plot_split(root_data: str, output: str) -> None:
    dataset = datasets.SeaTurtleID2022(f"{root_data}/SeaTurtleID2022")
    df = dataset.metadata.copy()
    df["date"] = pd.to_datetime(df["date"])
    splitter = splits.TimeProportionSplit()
    idx_train, idx_test = splitter.split(df)[0]
    plt.figure(figsize=(8, 4))
    splits.visualize_split(df.loc[idx_train], df.loc[idx_test], selection=10)
    save(f"{output}/split_time.png")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--root-data", default="/data/wildlife_datasets/data")
    parser.add_argument("--output", default="docs/images")
    args = parser.parse_args()

    os.makedirs(args.output, exist_ok=True)
    plot_mosaic(args.root_data, args.output)
    plot_views(args.root_data, args.output, idx=406)
    plot_masks(args.root_data, args.output)
    export_mask_samples(args.root_data, args.output, "docs/csv/NyalaData.csv", n_images=1, size=400)
    export_inpainting(args.output, "docs/csv/NyalaData.csv")
    plot_keypoints(args.root_data, args.output, idx=0)
    export_keypoint_samples(args.root_data, args.output, "docs/csv/CZoo.csv", n_images=1)
    export_creating_examples(args.root_data, "docs/examples")
    plot_split(args.root_data, args.output)
