# Adding datasets to the package

Datasets in the package are subclasses of `WildlifeDataset` written as described in [creating a dataset](creating.md). In addition, they describe the dataset by metadata, download it automatically, correct errors in the original labels and are tested. This page describes these parts and how to contribute the dataset to the package.

## Metadata

The class attribute `summary` describes the dataset. Its fields are described in [dataset-level summary](dataframe.md#dataset-level-summary). Datasets in the package must fill all of them, because they are used in the [overview of datasets](datasets.md) and in the groups in [choosing datasets](recommended.md).

```python exec="true" source="above" session="run2"
import pandas as pd

from wildlife_datasets.datasets import WildlifeDataset


class Test(WildlifeDataset):
    summary = {
        "n_images": 4,
        "n_images_identified": 4,
        "n_individuals": 2,
    }

    def create_catalogue(self) -> pd.DataFrame:
        df = pd.DataFrame(
            {
                "image_id": [1, 2, 3, 4],
                "identity": ["Lukas", "Vojta", "Lukas", "Vojta"],
                "path": ["img1.jpg", "img2.jpg", "img3.jpg", "img4.jpg"],
            }
        )
        return df
```

```python exec="true" source="above" result="console" session="run2"
Test(".").summary
print(Test(".").summary)  # markdown-exec: hide
```

The easiest way is to copy the `summary` of a similar existing dataset and modify it.

## Downloads

Downloads are added by inheriting from one of the predefined classes `DownloadKaggle`, `DownloadURL` and `DownloadHuggingFace`. They implement `get_data` and set `download_mode = "auto"`. With multiple inheritance, `WildlifeDataset` must always be the last parent. Examples can be taken from existing [datasets](https://github.com/WildlifeDatasets/wildlife-datasets/blob/main/wildlife_datasets/datasets/).

### Downloads from Kaggle

Datasets and competitions on [Kaggle](https://www.kaggle.com/) have addresses in one of two styles:

```
https://www.kaggle.com/competitions/animal-clef-2025
https://www.kaggle.com/datasets/wildlifedatasets/seaturtleid2022
```

It is sufficient to provide `kaggle_url` and `kaggle_type`:

```python
from wildlife_datasets.datasets import DownloadKaggle, WildlifeDataset


class AnimalCLEF2025(DownloadKaggle, WildlifeDataset):
    kaggle_url = "animal-clef-2025"
    kaggle_type = "competitions"


class SeaTurtleID2022(DownloadKaggle, WildlifeDataset):
    kaggle_url = "wildlifedatasets/seaturtleid2022"
    kaggle_type = "datasets"
```

Users need the [Kaggle setup](installation.md#kaggle-setup) to download these datasets.

### Downloads from URL

For a single file to download and extract, provide its address in `url` and its file name in `archive`. For multiple files, use the list `downloads` of pairs of addresses and file names:

```python
from wildlife_datasets.datasets import DownloadURL, WildlifeDataset


class CTai(DownloadURL, WildlifeDataset):
    url = "https://github.com/cvjena/chimpanzee_faces/archive/refs/heads/master.zip"
    archive = "master.zip"


class MacaqueFaces(DownloadURL, WildlifeDataset):
    downloads = [
        ("https://github.com/clwitham/MacaqueFaces/raw/master/ModelSet/MacaqueFaces.zip", "MacaqueFaces.zip"),
        (
            "https://github.com/clwitham/MacaqueFaces/raw/master/ModelSet/MacaqueFaces_ImageInfo.csv",
            "MacaqueFaces_ImageInfo.csv",
        ),
    ]
```

### Downloads from Hugging Face

Datasets stored in the [Hugging Face](https://huggingface.co/) datasets format are downloaded by `load_dataset(hf_url)` into the Hugging Face cache instead of `root`. Their images are not stored as files, so they have no paths. Instead, the default `get_image` reads image number `hf_index` from the split `split` of the loaded dataset `self.dataset`, and takes the image from its column `image_column`. Therefore, the class must provide:

- `hf_url`, the name of the dataset on Hugging Face,
- `image_column`, the name of the column with images if it is not `"image"`,
- `create_catalogue` which loads the dataset into `self.dataset` and creates the columns `split` and `hf_index` and a missing `path`.

The following example is a simplified version of [Chicks4FreeID](https://github.com/WildlifeDatasets/wildlife-datasets/blob/main/wildlife_datasets/datasets/chicks4free_id.py), which uses only its training split:

```python
import numpy as np
import pandas as pd
from datasets import load_dataset

from wildlife_datasets.datasets import DownloadHuggingFace, WildlifeDataset


class Chicks4FreeID(DownloadHuggingFace, WildlifeDataset):
    hf_url = "dariakern/Chicks4FreeID"
    image_column = "crop"

    def create_catalogue(self) -> pd.DataFrame:
        self.dataset = load_dataset(self.hf_url, "chicken-re-id-all-visibility")
        train = self.dataset["train"]
        df = pd.DataFrame(
            {
                "image_id": range(train.num_rows),
                "identity": train["identity"],
                "path": np.nan,
                "split": "train",
                "hf_index": range(train.num_rows),
            }
        )
        return self.finalize_catalogue(df)
```

The dataset is created without `root`, for example `Chicks4FreeID()`. Since the images are loaded in `create_catalogue`, the dataset cannot be recreated from a saved dataframe. If the Hugging Face dataset is organized differently, override `get_image`, as for example in [RedBeeReID](https://github.com/WildlifeDatasets/wildlife-datasets/blob/main/wildlife_datasets/datasets/red_bee_reid.py). For the same reasons, moving a dataset from Kaggle or URL to Hugging Face requires rewriting `create_catalogue`.

### Manual downloads

Datasets which cannot be downloaded automatically, for example because a license must be accepted first, set `download_mode = "manual"`. Their `_download` method raises an error with instructions, and the instructions are added to [download notes and fixes](preprocessing.md#manual-download-and-extracting). Datasets without `download_mode` are not included in `datasets.names_all`.

## Contributing to the package

New datasets are added by pull requests on [GitHub](https://github.com/WildlifeDatasets/wildlife-datasets). The dataset should be freely downloadable. The pull request consists of the following steps:

1. **Dataset class.** Add the class to a new file in [this folder](https://github.com/WildlifeDatasets/wildlife-datasets/blob/main/wildlife_datasets/datasets), with `create_catalogue`, downloads and a complete `summary` as described above.
2. **Import.** Import the class in [`wildlife_datasets/datasets/__init__.py`](https://github.com/WildlifeDatasets/wildlife-datasets/blob/main/wildlife_datasets/datasets/__init__.py), which adds it to `datasets.names_all`.
3. **Documentation.** Add a row to the [metadata table](metadata.md) and a grid of sample images.
4. **Tests.** Update the snapshot of the [real-data tests](testing.md#real-data-tests) and run them.

### Commands to run

The files for steps 3 and 4 are created and the tests are run from the repository root by

```bash
python scripts/release/metadata.py --root-data PATH_TO_DATASETS --dataset NewDataset
python scripts/release/plot_grid.py --root-data PATH_TO_DATASETS --dataset NewDataset
python wildlife_datasets/tests/real_data/test_real_datasets.py --write-snapshot --data-root PATH_TO_DATASETS
pytest -m real_data -k NewDataset --data-root PATH_TO_DATASETS
```

where `PATH_TO_DATASETS` is the folder containing the dataset in the subfolder `NewDataset` and `NewDataset` is the name of the dataset (without a possible `v2` suffix). The first command adds (or replaces) a single row in `docs/csv/metadata.csv`, the second one creates `docs/images/grid_NewDataset.png`. Other datasets do not need to be downloaded. Only the existing columns of the table are filled. New columns are added only when the whole table is regenerated, and only if they are filled in at least two datasets. If the dataset requires non-default arguments to load all its annotations, add them to `dataset_kwargs` in the script. The third command [updates the snapshot](testing.md#updating-the-snapshot) in `wildlife_datasets/tests/real_data/real_datasets_snapshot.json` for all datasets present in `PATH_TO_DATASETS` and the last command runs the real-data tests for the new dataset. Check the changes in the snapshot before committing them.

## Correcting labels

Errors in the original labels of the dataset are corrected in the method `fix_labels`.

??? note "Correcting labels"

    The method `fix_labels` is called by `finalize_catalogue` when `update_wrong_labels=True`. The class provides helpers for common corrections:

    ```python
    class CTai(DownloadURL, WildlifeDataset):
        def fix_labels(self, df: pd.DataFrame) -> pd.DataFrame:
            replace_identity = [
                ("Adult", self.unknown_name),
                ("Akouba", "Akrouba"),
            ]
            return self.fix_labels_replace_identity(df, replace_identity)
    ```

    | Method | Description |
    |---|---|
    | `fix_labels_replace_identity` | Renames identities, for example to fix typos. |
    | `fix_labels_group_identity` | Merges identities which depict the same individual. |
    | `fix_labels_remove_identity` | Removes identities. |
    | `fix_labels_replace_images` | Changes the identity of specific images. |

    All corrections must be described in [dataset modifications](preprocessing.md#dataset-modifications). Images of unknown individuals must have the identity `self.unknown_name`.
