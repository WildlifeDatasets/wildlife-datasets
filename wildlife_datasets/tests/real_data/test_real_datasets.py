import argparse
import inspect
import json
import os
import sys
import unittest

import numpy as np
import pandas as pd
import pytest
from huggingface_hub import CacheNotFound, scan_cache_dir

from wildlife_datasets import datasets
from wildlife_datasets.datasets.core.masks import MaskReader
from wildlife_datasets.tests.conftest import DEFAULT_DATA_ROOT

N_LOADED_IMAGES = 5
N_DECODED_MASKS = 5

OPTIONAL_COLUMN_TYPES = {
    "date": ["date"],
    "encounter_id": ["int", "float", "str"],
    "latitude": ["int", "float"],
    "longitude": ["int", "float"],
    "orientation": ["str"],
    "species": ["str"],
    "video": ["int", "str"],
    "frame_number": ["int"],
}

SNAPSHOT_PATH = os.path.join(os.path.dirname(__file__), "real_datasets_snapshot.json")


def _load_snapshot() -> dict:
    if not os.path.isfile(SNAPSHOT_PATH):
        return {}
    with open(SNAPSHOT_PATH) as file:
        return json.load(file)


_SNAPSHOT = _load_snapshot()


def expected_generated_masks(cls) -> int | None:
    """Number of usable generated masks or None if no masks are published for the dataset."""

    return _SNAPSHOT.get(cls.__name__, {}).get("generated_masks")


def _hf_dataset_cached(hf_url: str) -> bool:
    try:
        cache_info = scan_cache_dir()
    except CacheNotFound:
        return False
    return any(repo.repo_type == "dataset" and repo.repo_id == hf_url for repo in cache_info.repos)


def _optional_load_kwargs(cls, load_keypoints: bool, load_segmentation: bool) -> dict:
    """Builds extra create_catalogue kwargs to exercise on every real dataset.

    Introspects create_catalogue instead of hardcoding dataset names, so any dataset
    that later gains a load_keypoints or load_segmentation option is covered automatically.
    """

    parameters = inspect.signature(cls.create_catalogue).parameters
    options = {"load_keypoints": load_keypoints, "load_segmentation": load_segmentation}
    return {name: True for name, enabled in options.items() if enabled and name in parameters}


def _load_dataset(cls, data_root, on_missing, load_keypoints: bool = True, load_segmentation: bool = True):
    extra_kwargs = _optional_load_kwargs(cls, load_keypoints, load_segmentation)
    if cls.saved_to_system_folder:
        if not _hf_dataset_cached(cls.hf_url):
            on_missing(f"HuggingFace dataset not cached locally: {cls.hf_url}")
        return cls(**extra_kwargs)

    root = os.path.join(data_root, cls.display_name())
    if not os.path.isdir(root):
        on_missing(f"data not present locally: {root}")
    return cls(root, **extra_kwargs)


def _snapshot_entry(dataset) -> dict:
    return {
        "length": len(dataset),
        "first_image_ids": [str(x) for x in dataset.df["image_id"].iloc[:5]],
        "original_masks": len(_original_mask_positions(dataset)),
    }


def _original_mask_positions(dataset: datasets.WildlifeDataset) -> list[int]:
    return [int(i) for i in dataset._has_original_masks().to_numpy().nonzero()[0]]


def _generated_mask_positions(dataset: datasets.WildlifeDataset) -> list[int]:
    original = dataset._has_original_masks().to_numpy()
    return [i for i in range(len(dataset)) if not original[i] and dataset.has_mask(i)]


def _check_loaded_images(cls: type[datasets.WildlifeDataset], dataset: datasets.WildlifeDataset) -> None:
    step = max(1, len(dataset) // N_LOADED_IMAGES)
    for i in range(0, len(dataset), step)[:N_LOADED_IMAGES]:
        image = np.asarray(dataset[i].image)
        assert image.size > 0, f"{cls.__name__}: image {i} is empty"
        assert image.min() < image.max(), f"{cls.__name__}: image {i} has a single color"


def _check_decoded_masks(
    cls: type[datasets.WildlifeDataset], dataset: datasets.WildlifeDataset, positions: list[int]
) -> None:
    step = max(1, len(positions) // N_DECODED_MASKS)
    for i in positions[::step][:N_DECODED_MASKS]:
        item = dataset.load_item(i)
        width, height = item.image.size
        assert item.mask is not None, f"{cls.__name__}: mask {i} is missing"
        assert item.mask.shape == (height, width), f"{cls.__name__}: mask {i} does not fit the image"
        assert item.mask.any(), f"{cls.__name__}: mask {i} is empty"


def _has_type(col: pd.Series, allowed_type: str) -> bool:
    if allowed_type == "int":
        return pd.api.types.is_integer_dtype(col)
    if allowed_type == "float":
        return pd.api.types.is_float_dtype(col)
    if allowed_type == "str":
        return pd.api.types.is_string_dtype(col)
    if allowed_type == "date":
        try:
            pd.to_datetime(col)
        except (ValueError, TypeError):
            return False
        return True
    raise ValueError(f"Unknown type: {allowed_type}")


def _check_optional_column_types(cls: type[datasets.WildlifeDataset], df: pd.DataFrame) -> None:
    for col_name, allowed_types in OPTIONAL_COLUMN_TYPES.items():
        if col_name not in df.columns:
            continue
        col = df[col_name].dropna()
        if len(col) == 0:
            continue
        is_valid = any(_has_type(col, allowed_type) for allowed_type in allowed_types)
        assert is_valid, f"{cls.__name__}: column {col_name} has type {col.dtype}, allowed types = {allowed_types}"


def _check_snapshot(cls, dataset) -> None:
    expected = _SNAPSHOT.get(cls.__name__)
    if expected is None:
        raise AssertionError(f"{cls.__name__}: does not have a snapshot.")
    expected = {name: value for name, value in expected.items() if name != "generated_masks"}
    actual = _snapshot_entry(dataset)
    if actual != expected:
        raise AssertionError(f"{cls.__name__}: snapshot mismatch. Got {actual}, expected {expected}.")


@pytest.mark.parametrize("cls", datasets.names_all, ids=lambda cls: cls.__name__)
def test_load_dataset(cls: type[datasets.WildlifeDataset], data_root: str) -> None:
    dataset = _load_dataset(cls, data_root, pytest.fail)
    assert len(dataset) > 0, f"{cls.__name__} loaded with 0 rows"
    _check_snapshot(cls, dataset)
    _check_optional_column_types(cls, dataset.df)
    _check_loaded_images(cls, dataset)
    _check_decoded_masks(cls, dataset, _original_mask_positions(dataset))


@pytest.mark.parametrize(
    "cls",
    [cls for cls in datasets.names_all if expected_generated_masks(cls) is not None],
    ids=lambda cls: cls.__name__,
)
def test_generated_masks(cls: type[datasets.WildlifeDataset], data_root: str) -> None:
    expected = expected_generated_masks(cls)
    if MaskReader.from_cache(cls.masks_url) is None:
        pytest.fail(f"generated masks not downloaded: run {cls.__name__}.download_masks()")
    dataset = _load_dataset(cls, data_root, pytest.fail)
    positions = _generated_mask_positions(dataset)
    # The published masks are not pinned, so new masks may be added.
    assert len(positions) >= expected, f"{cls.__name__}: {len(positions)} generated masks, expected {expected}"
    _check_decoded_masks(cls, dataset, positions)


def _raise_skip(msg: str) -> None:
    raise unittest.SkipTest(msg)


def _count_generated_masks(cls, data_root: str) -> int | None:
    if cls.masks_url is None:
        return None
    cls.download_masks()
    dataset = _load_dataset(cls, data_root, _raise_skip, load_keypoints=False)
    return len(_generated_mask_positions(dataset))


def _write_snapshot(data_root: str) -> None:
    snapshot = dict(_SNAPSHOT)
    for cls in datasets.names_all:
        try:
            dataset = _load_dataset(cls, data_root, _raise_skip, load_keypoints=False)
        except unittest.SkipTest as e:
            print(f"{cls.__name__}: skipped ({e})")
            continue
        snapshot[cls.__name__] = _snapshot_entry(dataset)
        snapshot[cls.__name__]["generated_masks"] = _count_generated_masks(cls, data_root)
        print(f"{cls.__name__}: {snapshot[cls.__name__]}")
    with open(SNAPSHOT_PATH, "w") as file:
        json.dump(snapshot, file, indent=2, sort_keys=True)
        file.write("\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--write-snapshot", action="store_true")
    parser.add_argument("--data-root", default=DEFAULT_DATA_ROOT)
    args, remaining = parser.parse_known_args()
    if args.write_snapshot:
        _write_snapshot(args.data_root)
    else:
        pytest_args = [__file__, "-m", "real_data", f"--data-root={args.data_root}"]
        sys.exit(pytest.main(pytest_args + remaining))
