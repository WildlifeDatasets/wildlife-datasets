```python exec="true" session="run"
from wildlife_datasets import datasets, loader, metrics
import pandas as pd

df = pd.read_csv('docs/csv/MacaqueFaces.csv')
df = df.drop('Unnamed: 0', axis=1)
ds1 = datasets.MacaqueFaces('.', df)
ds1.metadata.drop(['category'], axis=1, inplace=True)

df = pd.read_csv('docs/csv/IPanda50.csv')
df = df.drop('Unnamed: 0', axis=1)
ds2 = datasets.IPanda50('.', df)

dataset = ds1
dataset_list = [ds1, ds2]
```

# Testing machine learning methods

The main goal of the package is to provide a simple way of testing machine learning methods on multiple wildlife re-identification datasets. This page combines loading, splitting and evaluation into one workflow.

```python
from wildlife_datasets import datasets, loader, metrics, splits
```

## Data preparation

The datasets need to be [downloaded first](tutorial_datasets.md#downloading-a-dataset). Assume that we have already downloaded the MacaqueFaces dataset into `data/MacaqueFaces`. Then we [load it](wildlife_dataset.md#loading-many-datasets) and save its dataframe for faster loading next time:

```python
dataset = loader.load_dataset(datasets.MacaqueFaces, "data", "dataframes")
```

Next, we [split](tutorial_splits.md) it into the training and testing sets. The following code creates a closed-set split, where the training and testing sets contain the same individuals, with 80% of images in the training set:

```python exec="true" source="above" result="console" session="run"
from wildlife_datasets import splits

splitter = splits.ClosedSetSplit(0.8)
idx_train, idx_test = splitter.split(dataset.metadata)[0]
df_train = dataset.metadata.loc[idx_train]
print(df_train) # markdown-exec: hide
```

and similarly the testing set

```python exec="true" source="above" result="console" session="run"
df_test = dataset.metadata.loc[idx_test]
print(df_test) # markdown-exec: hide
```

Images of unknown individuals are not included in the split. Therefore, the union of the training and testing sets may be smaller than the whole dataset. For subsets of the dataset, which load images, use `dataset.get_subset(idx_train)`.

## Write your ML method

Now write your method. We create a trivial method which always predicts the most frequent individual of the training set.

```python exec="true" source="above" session="run"
most_frequent = df_train["identity"].value_counts().index[0]
y_pred = [most_frequent] * len(df_test)
```

## Evaluate the method

The [metrics](metrics.md) have the same interface as in scikit-learn. We compute the accuracy and the balanced accuracy, which gives the same weight to all individuals:

```python exec="true" source="above" result="console" session="run"
y_true = df_test["identity"]
print(metrics.accuracy(y_true, y_pred))
print(metrics.balanced_accuracy(y_true, y_pred))
```

## Mass evaluation

For evaluation on multiple datasets, we first load them

```python
dataset_list = loader.load_datasets(
    [datasets.IPanda50, datasets.MacaqueFaces],
    "data",
    "dataframes",
)
```

and then run the same code in a loop

```python exec="true" source="above" result="console" session="run"
for dataset in dataset_list:
    idx_train, idx_test = splitter.split(dataset.metadata)[0]
    df_train = dataset.metadata.loc[idx_train]
    df_test = dataset.metadata.loc[idx_test]

    most_frequent = df_train["identity"].value_counts().index[0]
    y_pred = [most_frequent] * len(df_test)
    y_true = df_test["identity"]

    print(dataset.display_name(), metrics.balanced_accuracy(y_true, y_pred))
```

To evaluate on all datasets with some property, select the classes from `datasets.names_all` or use the groups described in [choosing datasets](recommended.md).
