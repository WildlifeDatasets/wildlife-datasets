```python exec="true" session="run" keep_print="True"
import io, sys

_stdout_stack = []

def _quiet_start():
    _stdout_stack.append(sys.stdout)
    sys.stdout = io.StringIO()

def _quiet_stop():
    buf = sys.stdout
    sys.stdout = _stdout_stack.pop()
    return buf.getvalue()

def print_array(x):
    if isinstance(x, dict):
        print('{')
        for key in x.keys():
            if isinstance(x[key], str):
                print(f" '{key}': '{x[key]}'")
            else:
                print(f" '{key}': {x[key]}")
        print('}')
    elif isinstance(x, list):
        print('[')
        for y in x:
            print(f" {y}")
        print(']')
```

```python exec="true" session="run"
from wildlife_datasets import analysis, datasets
import pandas as pd

df = pd.read_csv('docs/csv/MacaqueFaces.csv')
df = df.drop('Unnamed: 0', axis=1)
dataset = datasets.MacaqueFaces('.', df)
dataset.df.drop(['category'], axis=1, inplace=True)
```

# Getting started

This page shows the basic workflow: downloading a dataset, loading it and inspecting its content. It uses the small MacaqueFaces dataset, which is downloaded directly without any account.

## Downloading a dataset

Each dataset is represented by a class in `wildlife_datasets.datasets`. Its method `get_data` downloads and extracts the dataset into the given folder:

```python
from wildlife_datasets import analysis, datasets

datasets.MacaqueFaces.get_data("data/MacaqueFaces")
```

Calling `get_data` again only prints a warning, because the folder contains a mark that the download finished. Use `force=True` to download the dataset again.

Most datasets are downloaded automatically. Many of them are stored on Kaggle and need the [Kaggle setup](installation.md#kaggle-setup). A few datasets must be downloaded manually, as described in [processing datasets](preprocessing.md).

## Loading a dataset

When the dataset is downloaded, it is loaded by creating an instance of its class:

```python
dataset = datasets.MacaqueFaces("data/MacaqueFaces")
```

All dataset classes are subclasses of `WildlifeDataset` and share the same interface. The arguments for loading are described in [loading datasets](wildlife_dataset.md).

## The dataframe

The main component of a dataset is the dataframe `dataset.df` with one row per image. The columns `image_id`, `identity` and `path` are present in every dataset. Other columns, such as dates, bounding boxes or keypoints, depend on the dataset. They are described in [dataset format](dataframe.md).

```python exec="true" source="above" result="console" session="run"
dataset.df
print(dataset.df) # markdown-exec: hide
```

Since `dataset.df` is a pandas dataframe, all pandas operations can be used. For example, the number of images of each individual is

```python exec="true" source="above" result="console" session="run"
dataset.df["identity"].value_counts()
print(dataset.df["identity"].value_counts()) # markdown-exec: hide
```

Basic statistics, such as the number of individuals and the number of images per individual, are printed by

```python exec="true" source="above" result="console" session="run"
_quiet_start() # markdown-exec: hide
analysis.display_statistics(dataset.df)
print(_quiet_stop()) # markdown-exec: hide
```

## Images

Indexing the dataset returns an item with the image and its annotations. The index is the position in the dataframe.

```python
item = dataset[0]
item.image  # PIL image
item.label  # identity of the animal
item.bbox   # bounding box or None
item.mask   # segmentation mask or None
```

![](images/MacaqueFaces/Contrast/Dan/Macaque_Face_1.jpg)

A grid of sample images is plotted by

```python
dataset.plot_grid()
```

![](images/grid_MacaqueFaces.png)

Images can be cropped to bounding boxes or have their background removed by [views](views.md).

## Dataset summary

Each dataset contains a summary with information about the dataset as a whole, such as its license, publication year, number of individuals or whether the animals were photographed in the wild. All fields are described in [dataset-level metadata](dataframe.md#dataset-level-metadata).

```python exec="true" source="above" result="console" session="run"
dataset.summary
print_array(dataset.summary) # markdown-exec: hide
```

## All datasets

The classes of all available datasets are listed in `datasets.names_all`. Outdated versions of datasets are not included.

```python exec="true" source="above" result="console" session="run"
datasets.names_all
print_array([dataset_class.__name__ for dataset_class in datasets.names_all]) # markdown-exec: hide
```

Some dataset classes end with `v2`. These are newer versions of datasets whose download or format changed. Their name without the suffix is returned by `display_name()` and is used for folder names and in the documentation.

The package also exports groups of datasets, such as small datasets or datasets of the same species, which are described in [recommended datasets](recommended.md). The notebook [datasets_overview](https://github.com/WildlifeDatasets/wildlife-datasets/blob/main/examples/datasets_overview.ipynb) shows how to compare the datasets and select them by their summaries.

## Next steps

- [Loading datasets](wildlife_dataset.md) describes all arguments of datasets and how to load many datasets quickly.
- [Splits](tutorial_splits.md) and [evaluation metrics](metrics.md) describe how to evaluate methods.
- [Testing ML methods](methods.md) combines everything into one workflow.
- The [examples](https://github.com/WildlifeDatasets/wildlife-datasets/tree/main/examples) folder contains notebooks for the main use cases.
