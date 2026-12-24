# Adding new datasets

A new dataset is a subclass of `WildlifeDataset` which implements the method `create_catalogue`. This page describes how to write it, how to add downloads and metadata, and how to contribute the dataset to the package. For loading your own images without writing a class, see [using your own images](own_images.md).

## Minimal dataset

The method `create_catalogue` returns the [dataframe](dataframe.md) of the dataset, with at least the columns `image_id`, `identity` and `path`:

```python exec="true" source="above" session="run1"
import pandas as pd

from wildlife_datasets.datasets import WildlifeDataset


class Test(WildlifeDataset):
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

The dataset is then created by `Test(root)`, where `root` is the folder with the images and paths are relative to it. The dataframe is accessed by

```python exec="true" source="above" result="console" session="run1"
Test(".").metadata
print(Test(".").metadata)  # markdown-exec: hide
```

In practice, `create_catalogue` reads the original annotations from `self.root`, converts them into the unified format and returns `self.finalize_catalogue(df)`. This method corrects labels, renames the columns given by `col_path` and `col_label`, checks the types of all columns and the uniqueness of `image_id`, reorders the columns and checks that all files exist. The example above does not call it, because its files do not exist.

Useful helpers from `wildlife_datasets.datasets.utils` include `find_images`, which lists all images in a folder, and `create_id`, which creates unique ids from strings such as file names.

## Arguments of the dataset

Arguments of `create_catalogue` become arguments of the dataset. They are used for options such as loading keypoints:

```python
class Test(WildlifeDataset):
    def create_catalogue(self, load_keypoints: bool = False) -> pd.DataFrame: ...


dataset = Test(root, load_keypoints=True)
```

## Metadata

The class attribute `summary` describes the dataset. Its fields are described in [dataset-level metadata](dataframe.md#dataset-level-metadata). Datasets in the package must fill all of them, because they are used in the [overview of datasets](datasets.md) and in the groups in [choosing datasets](recommended.md).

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

### Downloads from Kaggle (recommended)

[Kaggle](https://www.kaggle.com/) provides free storage for datasets and competitions with fast downloads. The address has one of two styles:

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

### Downloads from Hugging Face (not recommended)

For datasets on [Hugging Face](https://huggingface.co/), provide `hf_url`. These datasets are stored in the Hugging Face cache instead of `root`, so the method `get_image` may need to be overridden, as for example in [this file](https://github.com/WildlifeDatasets/wildlife-datasets/blob/main/wildlife_datasets/datasets/chicks4free_id.py).

```python
from wildlife_datasets.datasets import DownloadHuggingFace, WildlifeDataset


class Chicks4FreeID(DownloadHuggingFace, WildlifeDataset):
    hf_url = "dariakern/Chicks4FreeID"
```

### Manual downloads

Datasets which cannot be downloaded automatically, for example because a license must be accepted first, set `download_mode = "manual"`. Their `_download` method raises an error with instructions, and the instructions are added to [download notes and fixes](preprocessing.md#manual-download-and-extracting). Datasets without `download_mode` are not included in `datasets.names_all`.

## Correcting labels

Errors in the original labels are corrected in the method `fix_labels`, which is called by `finalize_catalogue` when `update_wrong_labels=True`. The class provides helpers for common corrections:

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

## Contributing to the package

New datasets are integrated by pull requests on [GitHub](https://github.com/WildlifeDatasets/wildlife-datasets). The dataset should be freely downloadable. The pull request should contain:

- the dataset class in a new file in [this folder](https://github.com/WildlifeDatasets/wildlife-datasets/blob/main/wildlife_datasets/datasets), with `create_catalogue`, downloads and a complete `summary`,
- the import of the class in [`wildlife_datasets/datasets/__init__.py`](https://github.com/WildlifeDatasets/wildlife-datasets/blob/main/wildlife_datasets/datasets/__init__.py), which adds it to `datasets.names_all`,
- a row of the [metadata table](metadata.md) and a grid of sample images,
- an updated snapshot for the [real-data tests](testing.md#real-data-tests).

The row of the metadata table and the grid of sample images are created from the repository root by

```bash
python scripts/release/metadata.py --root-data PATH_TO_DATASETS --dataset NewDataset
python scripts/release/plot_grid.py --root-data PATH_TO_DATASETS --dataset NewDataset
```

where `PATH_TO_DATASETS` is the folder containing the dataset in the subfolder `NewDataset` and `NewDataset` is the name of the dataset (without a possible `v2` suffix). The first command adds (or replaces) a single row in `docs/csv/metadata.csv`, the second one creates `docs/images/grid_NewDataset.png`. Other datasets do not need to be downloaded. Only the existing columns of the table are filled. New columns are added only when the whole table is regenerated, and only if they are filled in at least two datasets. If the dataset requires non-default arguments to load all its annotations, add them to `dataset_kwargs` in the script.
