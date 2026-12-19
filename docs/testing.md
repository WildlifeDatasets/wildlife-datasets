# Testing

All tests are located in `wildlife_datasets/tests` and are run by `pytest`. Install the development dependencies first:

```bash
pip install -e .[dev]
```

The tests are split into three groups:

| Folder | Marker | Needs data | Run by default |
|---|---|---|---|
| `unit` | none | no | yes |
| `real_data` | `real_data` | local datasets | no |
| `download` | `download` | internet | no |

The markers are assigned automatically based on the folder in `conftest.py`. The default `pytest` options in `pyproject.toml` exclude the `real_data` and `download` groups.

## Unit tests

Unit tests use small synthetic data or the CSV files in `unit/csv`. They do not need any downloaded dataset and run in the CI on every supported Python version.

```bash
pytest
```

To run a single file:

```bash
pytest wildlife_datasets/tests/unit/test_id_splits.py
```

## Real-data tests

The test `real_data/test_real_datasets.py` loads every dataset from `datasets.names_all` from local data. For each dataset, it checks that:

- the dataset loads without an error,
- the dataset is not empty,
- its number of rows, its first five `image_id`s and its number of original masks match the snapshot stored in `real_data/real_datasets_snapshot.json`,
- several of its images can be loaded and are not empty or of a single color,
- several of its original masks can be loaded and fit the images.

For datasets with [generated masks](masks.md), a second test checks that several of the masks can be loaded and that their number is not lower than in the snapshot. It may be higher because new masks may be published at any time. The masks must be downloaded by `download_additional_data()` beforehand.

Datasets with the `load_keypoints` or `load_segmentation` argument are loaded with these annotations enabled. A dataset whose data are missing fails the test.

```bash
pytest -m real_data
pytest -m real_data --data-root PATH_TO_DATASETS
```

The default data root is `/data/wildlife_datasets/data`. Each dataset is expected in the subfolder `PATH_TO_DATASETS/DatasetName`. Hugging Face datasets are not loaded from the data root but from the Hugging Face cache.

To run the test for a single dataset:

```bash
pytest -m real_data -k MacaqueFaces
```

### Updating the snapshot

When a dataset is added or its catalogue intentionally changes, regenerate the snapshot:

```bash
python wildlife_datasets/tests/real_data/test_real_datasets.py --write-snapshot --data-root PATH_TO_DATASETS
```

This also downloads the generated masks. Datasets not present locally are skipped and keep their previous snapshot entries. Check the changes in `real_datasets_snapshot.json` before committing them.

## Download tests

The tests in `download` access the internet.

### Manual datasets

`download/test_manual_datasets.py` checks that every dataset with `download_mode = "manual"` raises an exception when its automatic download is called.

### Automatic datasets

`download/test_download.py` downloads every dataset with `download_mode = "auto"`. This is slow and needs a lot of disk space.

```bash
pytest -m download
pytest -m download --download-root PATH_TO_NEW_DOWNLOADS --data-root PATH_TO_DATASETS
```

The file contains two tests for images:

- `test_download` downloads each dataset to `--download-root` (default `/data/wildlife_datasets/data_test`). The dataset folder must be empty, and after the download it must contain the download marker and some data.
- `test_compare_downloaded` loads each freshly downloaded dataset and the same dataset from `--data-root`, and checks that both have identical metadata.

When a previous run was interrupted, use `--resume-download` to allow non-empty folders. Datasets that are already downloaded are skipped.

```bash
pytest -m download --resume-download
```

### Hugging Face datasets

Hugging Face datasets are downloaded by `load_dataset` into the Hugging Face cache (`~/.cache/huggingface` by default), not into `--download-root`. If a dataset is already cached, it is not downloaded again. Since `load_dataset` falls back to the cached copy when the repository can no longer be reached, `test_download` additionally checks that the repository still exists on the Hugging Face Hub. These datasets are not part of `test_compare_downloaded`.

### Generated masks

`test_download_additional_data` downloads the additional data of all datasets into the Hugging Face cache and checks that they can be loaded for all datasets, which have them according to the snapshot. For the other datasets, it checks that they have no `masks_url`. When it fails because new masks were published, update the snapshot.

```bash
pytest -m download -k test_download_additional_data
```

## Continuous integration

The GitHub workflow `.github/workflows/tests.yml` runs `pytest` (unit tests only) on Python 3.10 to 3.14.
