import argparse
import math
import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image

from wildlife_datasets import datasets, splits
from wildlife_datasets.datasets.core.dataset_image import apply_view


def save(file: str) -> None:
    plt.savefig(file, bbox_inches="tight", dpi=150)
    plt.close()


def plot_images(images: list[Image.Image], titles: list[str], n_cols: int) -> None:
    n_rows = math.ceil(len(images) / n_cols)
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(3 * n_cols, 2.6 * n_rows))
    axes = np.array(axes).flatten()
    for ax in axes:
        ax.axis("off")
    for ax, image, title in zip(axes, images, titles):
        ax.imshow(image)
        ax.set_title(title, fontsize=11)
    fig.tight_layout()


def first_with_mask(dataset: datasets.WildlifeDataset) -> int:
    for i in range(len(dataset)):
        if dataset.has_mask(i):
            return i
    raise ValueError("No image with a mask.")


def plot_views(root_data: str, output: str, idx: int) -> None:
    dataset = datasets.SeaTurtleID2022(f"{root_data}/SeaTurtleID2022")
    item = dataset.load_item(idx)
    views = [None, "bbox", "foreground", "background", "silhouette", "foreground_crop", "background_crop", "auto"]
    images = []
    titles = []
    for view in views:
        images.append(apply_view(item, view).image)
        titles.append("no view" if view is None else f'"{view}"')
    plot_images(images, titles, n_cols=4)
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
    plot_images(images, titles, n_cols=5)
    save(f"{output}/masks.png")


def align_eyes(image: Image.Image, points: dict) -> Image.Image:
    x0, y0 = points["right_eye"]
    x1, y1 = points["left_eye"]
    angle = math.degrees(math.atan2(y1 - y0, x1 - x0))
    center = ((x0 + x1) / 2, (y0 + y1) / 2)
    return image.rotate(angle, center=center)


def plot_keypoints(root_data: str, output: str, idx: int) -> None:
    dataset = datasets.CZoo(f"{root_data}/CZoo")
    fig = dataset.plot_keypoints(idx, show_names=False, color="yellow")
    fig.set_size_inches(4, 4)
    save(f"{output}/keypoints.png")

    image = dataset.load_item(idx).image
    points = dataset.metadata["keypoints"].iloc[idx]
    plot_images([image, align_eyes(image, points)], ["original", "aligned"], n_cols=2)
    save(f"{output}/keypoints_aligned.png")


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
    plot_views(args.root_data, args.output, idx=406)
    plot_masks(args.root_data, args.output)
    plot_keypoints(args.root_data, args.output, idx=0)
    plot_split(args.root_data, args.output)
