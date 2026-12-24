```python exec="true" session="run"
from wildlife_datasets.datasets import MacaqueFaces
import pandas as pd

df = pd.read_csv('docs/csv/MacaqueFaces.csv')
df = df.drop('Unnamed: 0', axis=1)
dataset = MacaqueFaces('docs/images', df)
```

# Loading datasets

All datasets are subclasses of `WildlifeDataset`. This page describes how they are created, what their arguments do and how to load many datasets quickly.

## Creating a dataset

A dataset is created from the folder where it was [downloaded](tutorial_datasets.md#downloading-a-dataset):

```python
from wildlife_datasets import datasets

dataset = datasets.MacaqueFaces("data/MacaqueFaces")
```

The class reads the original annotations, converts them into the [unified dataframe](dataframe.md) `dataset.metadata` and checks it. For large datasets, this may take some time. The dataframe can be saved and reused, as described in [loading many datasets](#loading-many-datasets).

## Arguments

All datasets accept the following arguments.

| Argument | Default | Description |
|---|---|---|
| `root` | `None` | Folder with the dataset. Paths in the dataframe are relative to it. |
| `df` | `None` | Existing dataframe. If given, it is used instead of reading the annotations. |
| `view` | `None` | [View](views.md) applied to loaded images, such as cropping to the bounding box. |
| `remove_unknown` | `False` | Whether images of unknown individuals are removed. |
| `update_wrong_labels` | `True` | Whether known labelling errors are corrected. |
| `check_files` | `True` | Whether the existence of all image files is checked. |
| `check_file_names` | `True` | Whether file names are checked for characters which may cause problems. |
| `remove_columns` | `False` | Whether columns with the same value in all rows are removed. |
| `col_path` | `"path"` | Name of the column with image paths. |
| `col_label` | `"identity"` | Name of the column with identities. |

### Unknown individuals

Some datasets contain images whose identity is not known. They have the identity `unknown` (`datasets.WildlifeDataset.unknown_name`). These images do not depict one individual, so they should not be used as a class in training. They can be removed when the dataset is created:

```python
dataset = datasets.HumpbackWhaleID("data/HumpbackWhaleID", remove_unknown=True)
```

[Splits](tutorial_splits.md) ignore unknown individuals automatically.

### Corrected labels

Some datasets contain errors in their labels, such as misspelled names, duplicated individuals or images of an individual assigned to another one. With `update_wrong_labels=True`, which is the default, these errors are corrected. **The identities may therefore differ from the original data.** The corrections are described in [dataset modifications](preprocessing.md#dataset-modifications). They are made in the following datasets:

```python exec="true"
from wildlife_datasets import datasets

names = []
for dataset_class in datasets.names_all:
    if dataset_class.fix_labels is not datasets.WildlifeDataset.fix_labels:
        names.append(dataset_class.display_name())
print(", ".join(names) + ".")
```

To keep the original labels, use `update_wrong_labels=False`. Some other changes, such as renaming the unknown identity of the original data to `unknown`, are always made.

### File checks

When the dataframe is created, the package checks that all images exist and that their names contain only characters which do not cause problems on any system. For datasets with many images on a slow disk, the existence check may take long. It can be switched off by `check_files=False`. Missing files then raise an error only when the image is loaded.

### Column names

The columns with image paths and identities are called `path` and `identity`. Some libraries expect other names. The arguments `col_path` and `col_label` rename these columns:

```python
dataset = datasets.MacaqueFaces("data/MacaqueFaces", col_label="label")
```

The splits and the analysis functions accept the same `col_label` argument.

### Dataset-specific arguments

Some datasets have additional arguments, for example to load keypoints, which are not loaded by default, or to select one of several versions of the images:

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

For example, keypoints of CHIRP are loaded by

```python
dataset = datasets.CHIRP("data/CHIRP", load_keypoints=True)
```

## Accessing images

Indexing the dataset returns an item with the image and its annotations. The index is the position in the dataframe, not its index.

```python
item = dataset[0]
```

The item has the following attributes:

| Attribute | Description |
|---|---|
| `image` | RGB image as a PIL image. |
| `label` | Identity of the animal. |
| `bbox` | Bounding box `[x, y, width, height]`, or `None` if not available. |
| `mask` | Boolean [segmentation mask](masks.md) of the animal, or `None` if not available. |
| `idx` | Position of the image in the dataset. |

The [view](views.md) of the dataset is applied to the item. The original item without any view is returned by `dataset.load_item(idx)`.

```python exec="true" source="above" result="console" session="run"
dataset.metadata.iloc[0]
print(dataset.metadata.iloc[0]) # markdown-exec: hide
```

```python exec="true" source="above" result="console" session="run"
dataset[0].label
print(dataset[0].label) # markdown-exec: hide
```

Numerical labels, which are needed by most machine learning libraries, are created by

```python
labels, label_names = pd.factorize(dataset.metadata["identity"])
```

## Subsets

A subset of the dataset is created by `get_subset` with labels of the dataframe index or a boolean mask. It returns a new dataset of the same class:

```python
mask = dataset.metadata["date"] < "2015-01-01"
dataset_old = dataset.get_subset(mask)
```

The dataframe of the subset has a new index starting from zero.

## Outdated datasets

When a dataset changes, for example because its authors published a new version, the package adds a new class with the suffix `v2`. The original class is kept for reproducibility, but it shows a warning when used, and it is not included in `datasets.names_all`. Both classes use the same folder name, returned by `display_name()`.

## Loading many datasets

Creating the dataframe reads all annotations and checks all files, which may be slow. The function `load_dataset` saves the dataframe into a pickle file and reuses it in the next calls:

```python
from wildlife_datasets import datasets, loader

dataset = loader.load_dataset(datasets.MacaqueFaces, "data", "dataframes")
```

The dataset is loaded from `data/MacaqueFaces` and its dataframe is saved into `dataframes/MacaqueFaces.pkl`. The first call is as slow as creating the dataset, the following ones are fast. Other arguments are passed to the dataset:

```python
dataset = loader.load_dataset(datasets.MacaqueFaces, "data", "dataframes", view="bbox")
```

!!! warning

    The saved dataframe is used even when the dataset files or the package change. Arguments used when reading the annotations, such as `update_wrong_labels` or the [dataset-specific arguments](#dataset-specific-arguments), have no effect when the dataframe is loaded from the file. After such changes, delete the `.pkl` file or use `overwrite=True` to create the dataframe again:

    ```python
    dataset = loader.load_dataset(datasets.MacaqueFaces, "data", "dataframes", overwrite=True)
    ```

Multiple datasets are loaded by `load_datasets`. All of them must be downloaded into subfolders of `data`:

```python
names = [datasets.MacaqueFaces, datasets.IPanda50]
dataset_list = loader.load_datasets(names, "data", "dataframes")
```
