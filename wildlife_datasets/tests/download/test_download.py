import os

import pandas as pd
import pytest
from huggingface_hub import HfApi

from wildlife_datasets import datasets
from wildlife_datasets.datasets.core.masks import MaskReader
from wildlife_datasets.tests.real_data.test_real_datasets import expected_generated_masks

AUTO_DATASETS = [cls for cls in datasets.names_all if cls.download_mode == "auto"]
LOCAL_AUTO_DATASETS = [cls for cls in AUTO_DATASETS if not cls.saved_to_system_folder]
COMPARE_IGNORE = {
    "AnimalCLEF2025": ["identity"],
    "AnimalCLEF2026": ["identity", "Usage"],
    "TurtlesOfSMSRC": ["species"],
}


@pytest.mark.parametrize("cls", AUTO_DATASETS, ids=lambda cls: cls.__name__)
def test_download(cls: type[datasets.WildlifeDataset], download_root: str, resume_download: bool) -> None:
    root = os.path.join(download_root, cls.display_name())
    if os.path.isdir(root) and not resume_download:
        assert not os.listdir(root), f"{cls.__name__}: download folder {root} is not empty"
    cls.get_data(root)
    if cls.saved_to_system_folder:
        HfApi().dataset_info(cls.hf_url)
        return

    marker = os.path.join(root, cls.download_mark_name)
    assert os.path.exists(marker), f"{cls.__name__}: download marker missing in {root}"
    files = set(os.listdir(root)) - {cls.download_mark_name, cls.license_file_name}
    assert files, f"{cls.__name__}: no data downloaded to {root}"


@pytest.mark.parametrize("cls", datasets.names_all, ids=lambda cls: cls.__name__)
def test_download_additional_data(cls: type[datasets.WildlifeDataset]) -> None:
    if expected_generated_masks(cls) is None:
        assert cls.masks_url is None, f"{cls.__name__}: masks_url is set but the snapshot has no generated masks"
        return
    cls.download_additional_data()
    reader = MaskReader.from_hub(cls.masks_url, local_files_only=True)
    assert reader is not None, f"{cls.__name__}: masks not found in the Hugging Face cache"


@pytest.mark.parametrize("cls", LOCAL_AUTO_DATASETS, ids=lambda cls: cls.__name__)
def test_compare_downloaded(cls: type[datasets.WildlifeDataset], download_root: str, data_root: str) -> None:
    root_new = os.path.join(download_root, cls.display_name())
    root_old = os.path.join(data_root, cls.display_name())
    assert os.path.isdir(root_new), f"{cls.__name__}: not downloaded to {root_new}"
    assert os.path.isdir(root_old), f"{cls.__name__}: no local data in {root_old}"

    dataset_new = cls(root_new)
    dataset_old = cls(root_old)
    ignore = COMPARE_IGNORE.get(cls.__name__, [])
    metadata_new = dataset_new.metadata.drop(columns=ignore, errors="ignore")
    metadata_old = dataset_old.metadata.drop(columns=ignore, errors="ignore")
    pd.testing.assert_frame_equal(metadata_new, metadata_old)
