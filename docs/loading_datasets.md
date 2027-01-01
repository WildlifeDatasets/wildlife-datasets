```python exec="true" session="run"
import pandas as pd

from wildlife_datasets.datasets import MacaqueFaces

df = pd.read_csv("docs/csv/MacaqueFaces.csv")
df = df.drop("Unnamed: 0", axis=1)
dataset = MacaqueFaces("docs/images", df, check_files=False)
```

# Loading datasets

Every dataset in the package is a subclass of `WildlifeDataset` and is used in the same way: create it from its folder, look at its metadata, load images and select the part you need. This page follows these steps on MacaqueFaces and then shows how to load many datasets quickly.

## Creating a dataset

A dataset is created from the folder where it was [downloaded](getting_started.md#downloading-a-dataset):

```python
from wildlife_datasets.datasets import MacaqueFaces

MacaqueFaces.get_data("data/MacaqueFaces")
dataset = MacaqueFaces("data/MacaqueFaces")
```

The class reads the original annotations, converts them into the [unified dataframe](dataset_format.md) `dataset.metadata` and performs basic checks, such as existence of images.

## Looking at the metadata

Each row of `dataset.metadata` describes one image. Every dataset has the columns `image_id`, `identity` and `path`, other columns depend on the dataset and are described in [dataset format](dataset_format.md):

```python exec="true" source="above" result="console" session="run"
dataset.metadata.iloc[0]
print(dataset.metadata.iloc[0])  # markdown-exec: hide
```

Some images show animals whose identity is unknown. They have the identity `unknown`. These images do not depict one individual, so they should not be used as a class in training. They can be removed when the dataset is created:

```python
dataset = datasets.HumpbackWhaleID("data/HumpbackWhaleID", remove_unknown=True)
```

[Splits](splits.md) ignore unknown individuals automatically.

## Loading images

Indexing the dataset returns an item with the image and its annotations.

```python exec="true" source="above" result="console" session="run"
item = dataset[0]
item.label
print(item.label)  # markdown-exec: hide
```

The item has the following attributes:

| Attribute | Description |
|---|---|
| `image` | RGB image as a PIL image. |
| `label` | Identity of the animal. |
| `bbox` | Bounding box `[x, y, width, height]`, or `None` if not available. |
| `mask` | Boolean [segmentation mask](masks.md) of the animal, or `None` if not available. |
| `idx` | Position of the image in the dataset. |

The [view](views.md) of the dataset, such as cropping to the bounding box, is applied to the item. The original item without any view is returned by `dataset.load_item(0)`.

`dataset.plot_grid()` plots a grid of random images with the dataset view applied. Specific images are plotted by their positions:

```python
idx_dan = dataset.metadata["identity"] == "Dan"
dataset.plot_grid(idx=idx_dan, n_rows=1, n_cols=4)
```

## Selecting a subset

A subset of the dataset is created by `get_subset` with labels of the dataframe index or a boolean mask. It returns a new dataset of the same class:

```python exec="true" source="above" result="console" session="run"
idx_dan = dataset.metadata["identity"] == "Dan"  # markdown-exec: hide
dataset_dan = dataset.get_subset(idx_dan)
len(dataset_dan)
print(len(dataset_dan))  # markdown-exec: hide
```

The dataframe of the subset has a new index starting from zero.

## Loading multiple datasets

Creating the dataframe reads all annotations and checks all files, which may be slow. The function `load_dataset` saves the dataframe into a pickle file and reuses it in the next calls:

```python
from wildlife_datasets import datasets, loader

dataset = loader.load_dataset(datasets.MacaqueFaces, "data", "dataframes")
```

The dataset is loaded from `data/MacaqueFaces` and its dataframe is saved into `dataframes/MacaqueFaces.pkl`. The first call is as slow as creating the dataset, the following ones are fast. Other arguments are passed to the dataset:

```python
dataset = loader.load_dataset(datasets.MacaqueFaces, "data", "dataframes", view="bbox")
```

Multiple datasets are loaded by `load_datasets`. All of them must be downloaded into subfolders of `data`:

```python
names = [datasets.MacaqueFaces, datasets.IPanda50]
dataset_list = loader.load_datasets(names, "data", "dataframes")
```

!!! warning

    The saved dataframe is used even when the dataset files or the package change. Arguments used when reading the annotations, such as `update_wrong_labels` or the [dataset-specific arguments](#dataset-specific-arguments), have no effect when the dataframe is loaded from the file. After such changes, delete the `.pkl` file or use `overwrite=True` to create the dataframe again:

    ```python
    dataset = loader.load_dataset(datasets.MacaqueFaces, "data", "dataframes", overwrite=True)
    ```

## Options

All datasets accept the following arguments. Most of them are rarely needed and are described in more detail below.

| Argument | Default | Description |
|---|---|---|
| `root` | `None` | Folder with the dataset. Paths in the dataframe are relative to it. |
| `df` | `None` | Existing dataframe. If given, it is used instead of reading the annotations. |
| `view` | `None` | [View](views.md) applied to loaded images, such as cropping to the bounding box. |
| `remove_unknown` | `False` | Whether images of [unknown individuals](#looking-at-the-metadata) are removed. |
| `update_wrong_labels` | `True` | Whether known labelling errors are [corrected](#corrected-labels). |
| `check_files` | `True` | Whether the existence of all image files is [checked](#file-checks). |
| `check_file_names` | `True` | Whether file names are [checked](#file-checks) for characters which may cause problems. |
| `remove_columns` | `False` | Whether columns with the same value in all rows are removed. |
| `col_path` | `"path"` | Name of the [column](#column-names) with image paths. |
| `col_label` | `"identity"` | Name of the [column](#column-names) with identities. |

### Corrected labels

Some datasets contain errors in their labels, such as misspelled names, duplicated individuals or images of an individual assigned to another one. With `update_wrong_labels=True`, which is the default, these errors are corrected. **The identities may therefore differ from the original data.** To keep the original labels, use `update_wrong_labels=False`. Some other changes, such as renaming the unknown identity of the original data to `unknown`, are always made.

??? note "Datasets with corrected labels"

    The corrections are described in [dataset modifications](download_notes.md#dataset-modifications). They are made in the following datasets:

    ```python exec="true"
    from wildlife_datasets import datasets

    names = []
    for dataset_class in datasets.names_all:
        if dataset_class.fix_labels is not datasets.WildlifeDataset.fix_labels:
            names.append(dataset_class.display_name())
    print(", ".join(names) + ".")
    ```

### File checks

When the dataframe is created, the package checks that all images exist and that their names contain only characters which do not cause problems on any system. For datasets with many images on a slow disk, the existence check may take long. It can be switched off by `check_files=False`. Missing files then raise an error only when the image is loaded.

### Column names

The columns with image paths and identities are called `path` and `identity`. Some libraries expect other names. The arguments `col_path` and `col_label` rename these columns:

```python
dataset = datasets.MacaqueFaces("data/MacaqueFaces", col_label="label")
```

The splits and the analysis functions accept the same `col_label` argument.

### Dataset-specific arguments

Some datasets have additional arguments, for example to load [keypoints](keypoints.md), which are not loaded by default, or to select one of several versions of the images. For example, keypoints of CHIRP are loaded by

```python
dataset = datasets.CHIRP("data/CHIRP", load_keypoints=True)
```

??? note "All dataset-specific arguments"

    ```python exec="true"
    import inspect

    from wildlife_datasets import datasets

    print("| Dataset | Arguments |")
    print("|---|---|")
    for dataset_class in datasets.names_all:
        signature = inspect.signature(dataset_class.create_catalogue)
        arguments = []
        for name, parameter in signature.parameters.items():
            if name == "self" or parameter.kind in (parameter.VAR_KEYWORD, parameter.VAR_POSITIONAL):
                continue
            arguments.append(f"`{name}={parameter.default!r}`")
        if arguments:
            print(f"| {dataset_class.display_name()} | {', '.join(arguments)} |")
    ```

## Outdated datasets

When a dataset changes, for example because its authors published a new version, the package adds a new class with the suffix `v2`. The original class is kept for reproducibility, but it shows a warning when used, and it is not included in `datasets.names_all`. Both classes use the same folder name, returned by `display_name()`.
