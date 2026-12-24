```python exec="true" session="run"
import pandas as pd

from wildlife_datasets import datasets, loader, metrics

df = pd.read_csv("docs/csv/MacaqueFaces.csv")
df = df.drop("Unnamed: 0", axis=1)
ds1 = datasets.MacaqueFaces(".", df)
ds1.metadata.drop(["category"], axis=1, inplace=True)

df = pd.read_csv("docs/csv/IPanda50.csv")
df = df.drop("Unnamed: 0", axis=1)
ds2 = datasets.IPanda50(".", df)

dataset = ds1
dataset_list = [ds1, ds2]
```

# Integration with WildlifeTools

The main goal of the package is to provide a simple way of testing machine learning methods on multiple wildlife re-identification datasets. This page combines loading, splitting and evaluation into one workflow and shows how to train models with [WildlifeTools](https://github.com/WildlifeDatasets/wildlife-tools).

```python
from wildlife_datasets import datasets, loader, metrics, splits
```

## Data preparation

The datasets need to be [downloaded first](tutorial_datasets.md#downloading-a-dataset). Assume that we have already downloaded the MacaqueFaces dataset into `data/MacaqueFaces`. Then we [load it](wildlife_dataset.md#loading-multiple-datasets) and save its dataframe for faster loading next time:

```python
dataset = loader.load_dataset(datasets.MacaqueFaces, "data", "dataframes")
```

Next, we [split](tutorial_splits.md) it into the training and testing sets. The following code creates a closed-set split, where the training and testing sets contain the same individuals, with 80% of images in the training set:

```python exec="true" source="above" result="console" session="run"
from wildlife_datasets import splits

splitter = splits.ClosedSetSplit(0.8)
idx_train, idx_test = splitter.split(dataset.metadata)[0]
df_train = dataset.metadata.loc[idx_train]
print(df_train)  # markdown-exec: hide
```

and similarly the testing set

```python exec="true" source="above" result="console" session="run"
df_test = dataset.metadata.loc[idx_test]
print(df_test)  # markdown-exec: hide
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

## Training models

WildlifeDatasets loads and describes the data. It does not train models: datasets return PIL images with their annotations, and transformations such as resizing, normalization, augmentation or conversion to tensors are not part of the package. Training is done by [WildlifeTools](https://github.com/WildlifeDatasets/wildlife-tools), which provides feature extraction, similarity matching and training of re-identification models such as [MegaDescriptor](https://huggingface.co/BVRA/MegaDescriptor-L-384).

!!! note

    Datasets now return an item with the image, mask and identity instead of a tuple, and the arguments `transform`, `load_label` and `factorize_label` were removed. WildlifeTools is being updated to support this format. Until then, the datasets can be used with PyTorch as shown below.

### Using datasets with PyTorch

A PyTorch dataset needs images converted to tensors and numerical labels. The following wrapper creates them from any dataset:

```python
import pandas as pd
import torchvision.transforms as T
from torch.utils.data import Dataset

from wildlife_datasets import datasets


class TorchDataset(Dataset):
    def __init__(self, dataset, transform):
        self.dataset = dataset
        self.transform = transform
        self.labels, self.label_names = pd.factorize(dataset.metadata["identity"])

    def __len__(self) -> int:
        return len(self.dataset)

    def __getitem__(self, idx: int):
        image = self.dataset[idx].image
        return self.transform(image), self.labels[idx]


transform = T.Compose(
    [
        T.Resize([384, 384]),
        T.ToTensor(),
        T.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
    ]
)
dataset = datasets.MacaqueFaces("data/MacaqueFaces", view="auto", remove_unknown=True)
torch_dataset = TorchDataset(dataset, transform)
```

The [view](views.md) of the dataset, here `"auto"`, crops the images to the animal before the transformation is applied. Images of unknown individuals are removed by `remove_unknown=True`, because they would otherwise form one class of different animals.

For training and testing sets, create the wrapper from [subsets](wildlife_dataset.md#selecting-a-subset) of the dataset. Factorize the labels on the whole dataset first if the same label must mean the same individual in both sets.

### Pretrained models

[MegaDescriptor](https://huggingface.co/BVRA/MegaDescriptor-L-384) is a model pretrained on many datasets of this package. It is loaded by `timm`:

```python
import timm

model = timm.create_model("hf-hub:BVRA/MegaDescriptor-L-384", num_classes=0, pretrained=True)
```

The model returns a feature vector for each image. Individuals are then identified by comparing the features of query images with the features of a database of known images. The notebook [cfr](https://github.com/WildlifeDatasets/wildlife-datasets/blob/main/examples/cfr.ipynb) shows a full example of feature extraction and evaluation with MegaDescriptor-T-224. For training and fine-tuning, see the [WildlifeTools documentation](https://wildlifedatasets.github.io/wildlife-tools/).

!!! warning

    MegaDescriptor was trained on many datasets of this package. Evaluating it on these datasets may overestimate its performance on new data.
