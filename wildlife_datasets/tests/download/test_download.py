import os

import pandas as pd
import pytest

from wildlife_datasets import datasets

SKIP_DATASETS = {
    "Drosophila": "slow to download",
}

AUTO_DATASETS = [cls for cls in datasets.names_all if cls.download_mode == "auto" and cls.__name__ not in SKIP_DATASETS]
LOCAL_AUTO_DATASETS = [cls for cls in AUTO_DATASETS if not cls.saved_to_system_folder]


@pytest.mark.parametrize("cls", AUTO_DATASETS, ids=lambda cls: cls.__name__)
def test_download(cls: type[datasets.WildlifeDataset], download_root: str, resume_download: bool) -> None:
    root = os.path.join(download_root, cls.display_name())
    if os.path.isdir(root) and not resume_download:
        assert not os.listdir(root), f"{cls.__name__}: download folder {root} is not empty"
    cls.get_data(root)
    if cls.saved_to_system_folder:
        return

    marker = os.path.join(root, cls.download_mark_name)
    assert os.path.exists(marker), f"{cls.__name__}: download marker missing in {root}"
    files = set(os.listdir(root)) - {cls.download_mark_name, cls.license_file_name}
    assert files, f"{cls.__name__}: no data downloaded to {root}"


@pytest.mark.parametrize("cls", LOCAL_AUTO_DATASETS, ids=lambda cls: cls.__name__)
def test_compare_downloaded(cls: type[datasets.WildlifeDataset], download_root: str, data_root: str) -> None:
    root_new = os.path.join(download_root, cls.display_name())
    root_old = os.path.join(data_root, cls.display_name())
    assert os.path.isdir(root_new), f"{cls.__name__}: not downloaded to {root_new}"
    assert os.path.isdir(root_old), f"{cls.__name__}: no local data in {root_old}"

    dataset_new = cls(root_new)
    dataset_old = cls(root_old)
    pd.testing.assert_frame_equal(dataset_new.metadata, dataset_old.metadata)
