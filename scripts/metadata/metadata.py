"""Create docs/csv/metadata.csv with the coverage of optional columns for each dataset.

Each cell of the output contains the fraction of images with a non-missing value in the column.
Without arguments, all datasets are loaded and the file is created from scratch. Only columns
filled in at least two datasets are kept. With `--dataset`, only the row of the given dataset is
added or replaced in the existing file and no new columns are added.

The column `segmentation` contains original masks. The column `segmentation_generated` contains images
without an original mask, for which a generated mask is available. Generated masks are downloaded into
the Hugging Face cache.
"""

import argparse
import os

import pandas as pd
from tqdm import tqdm

from wildlife_datasets.datasets import WildlifeDataset, names_all

ignore_datasets = [
    "BalearicLizardSegmented",
    "BirdIndividualIDSegmented",
    "SealIDSegmented",
    "AnimalCLEF2025",
    "AnimalCLEF2026",
    "WildlifeReID10k",
]
dataset_kwargs = {
    "BrownBearHeads": {"load_keypoints": True},
    "CHIRP": {"load_keypoints": True, "load_segmentation": True},
    "Melops": {"load_keypoints": True, "bbox": "head"},
}
columns_drop = ["image_id", "identity", "path", "hf_index", "age_group", "original_identity", "mask_id"]
coordinate_columns = ("latitude", "longitude")
columns_order = [
    "bbox",
    "segmentation",
    "segmentation_generated",
    "split",
    "date",
    "encounter_id",
    "orientation",
    "keypoints",
    "species",
    "video",
    "frame_number",
    "capture_device",
    "age",
    "gender",
    "image_quality",
    "latitude/longitude",
    "location",
]


def load_metadata(root_data: str, name: str) -> pd.DataFrame:
    dataset_class = datasets_by_name[name]
    kwargs = dataset_kwargs.get(name, {})
    root = os.path.join(root_data, name)
    if dataset_class._find_published_masks() is None:
        return dataset_class(root, **kwargs).metadata
    dataset_class.get_masks()
    dataset = dataset_class(root, masks=True, **kwargs)
    return add_generated_masks(dataset)


def add_generated_masks(dataset: WildlifeDataset) -> pd.DataFrame:
    metadata = dataset.metadata.copy()
    has_mask = pd.Series([dataset.has_mask(i) for i in range(len(dataset))], index=metadata.index)
    if "segmentation" in metadata:
        has_mask = has_mask & metadata["segmentation"].isna()
    metadata["segmentation_generated"] = has_mask.where(has_mask)
    return metadata


def coverage(metadata: pd.DataFrame, column: str) -> float:
    if metadata.empty:
        return 0.0
    if column == "split":
        split_columns = [col for col in metadata.columns if col == "split" or col.startswith("split_")]
        populated = metadata[split_columns].notna().any(axis=1)
    elif column == "latitude/longitude":
        populated = metadata.reindex(columns=coordinate_columns).notna().all(axis=1)
    elif column not in metadata.columns:
        return 0.0
    else:
        populated = metadata[column].notna()
    return float(populated.mean())


def available_columns(metadata: pd.DataFrame) -> list[str]:
    available = {"split" if col.startswith("split_") else col for col in metadata.columns}
    if available.issuperset(coordinate_columns):
        available.add("latitude/longitude")
    available = available.difference(coordinate_columns).difference(columns_drop)
    return sorted(available)


def create_row(metadata: pd.DataFrame) -> pd.Series:
    columns = available_columns(metadata)
    row = pd.Series({column: coverage(metadata, column) for column in columns}, dtype=float)
    # Reserve 0 and 1 for genuinely empty and complete coverage.
    partial = row.gt(0) & row.lt(1)
    rounded = row.round(3).clip(0.001, 0.999)
    return row.where(~partial, rounded).replace(0, pd.NA)


def sort_table(table: pd.DataFrame) -> pd.DataFrame:
    ordered = [col for col in columns_order if col in table]
    table = table[ordered + sorted(col for col in table if col not in ordered)]
    table = table.loc[sorted(table.index, key=str.lower)]
    table.index.name = "dataset"
    return table


def create_table(root_data: str, names: list[str]) -> pd.DataFrame:
    rows = {}
    for name in tqdm(names):
        metadata = load_metadata(root_data, name)
        rows[name] = create_row(metadata)
    return pd.DataFrame(rows).T


def filter_columns(table: pd.DataFrame, min_count: int = 2) -> pd.DataFrame:
    return table.loc[:, table.notna().sum() >= min_count]


def update_table(table: pd.DataFrame, output: str) -> pd.DataFrame:
    existing = pd.read_csv(output, index_col="dataset")
    existing = existing.drop(index=table.index, errors="ignore")
    table = table.reindex(columns=existing.columns)
    return pd.concat([existing, table])


datasets_by_name = {
    dataset_class.display_name(): dataset_class
    for dataset_class in names_all
    if dataset_class.display_name() not in ignore_datasets
}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--root-data", default="/data/wildlife_datasets/data")
    parser.add_argument("--output", default="docs/csv/metadata.csv")
    parser.add_argument("--dataset", help="Only add or replace the row of this dataset.")
    args = parser.parse_args()

    if args.dataset is None:
        names = list(datasets_by_name)
    elif args.dataset in datasets_by_name:
        names = [args.dataset]
    else:
        parser.error(f"Unknown or ignored dataset: {args.dataset}")

    table = create_table(args.root_data, names)
    if args.dataset is None:
        table = filter_columns(table)
    else:
        table = update_table(table, args.output)
    table = sort_table(table)
    table.to_csv(args.output)
    print(f"Saved {table.shape[0]} datasets and {table.shape[1]} columns to {args.output}")
