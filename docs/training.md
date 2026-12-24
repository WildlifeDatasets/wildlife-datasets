# Training machine learning models

WildlifeDatasets loads and describes the data. It does not train models: datasets return PIL images with their annotations, and transformations such as resizing, normalization, augmentation or conversion to tensors are not part of the package. Training is done by [WildlifeTools](https://github.com/WildlifeDatasets/wildlife-tools), which provides feature extraction, similarity matching and training of re-identification models such as [MegaDescriptor](https://huggingface.co/BVRA/MegaDescriptor-L-384).

!!! note

    Datasets now return an item with the image, mask and identity instead of a tuple, and the arguments `transform`, `load_label` and `factorize_label` were removed. WildlifeTools is being updated to support this format. Until then, the datasets can be used with PyTorch as shown below.

## Using datasets with PyTorch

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


transform = T.Compose([
    T.Resize([384, 384]),
    T.ToTensor(),
    T.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
])
dataset = datasets.MacaqueFaces("data/MacaqueFaces", view="auto", remove_unknown=True)
torch_dataset = TorchDataset(dataset, transform)
```

The [view](views.md) of the dataset, here `"auto"`, crops the images to the animal before the transformation is applied. Images of unknown individuals are removed by `remove_unknown=True`, because they would otherwise form one class of different animals.

For training and testing sets, create the wrapper from [subsets](wildlife_dataset.md#subsets) of the dataset. Factorize the labels on the whole dataset first if the same label must mean the same individual in both sets.

## Pretrained models

[MegaDescriptor](https://huggingface.co/BVRA/MegaDescriptor-L-384) is a model pretrained on many datasets of this package. It is loaded by `timm`:

```python
import timm

model = timm.create_model("hf-hub:BVRA/MegaDescriptor-L-384", num_classes=0, pretrained=True)
```

The model returns a feature vector for each image. Individuals are then identified by comparing the features of query images with the features of a database of known images. The notebook [cfr](https://github.com/WildlifeDatasets/wildlife-datasets/blob/main/examples/cfr.ipynb) shows a full example of feature extraction and evaluation with MegaDescriptor-T-224. For training and fine-tuning, see the [WildlifeTools documentation](https://wildlifedatasets.github.io/wildlife-tools/).

!!! warning

    MegaDescriptor was trained on many datasets of this package. Evaluating it on these datasets may overestimate its performance on new data.
