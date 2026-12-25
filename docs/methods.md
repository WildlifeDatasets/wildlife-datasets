# Integration with WildlifeTools

WildlifeDatasets loads, splits and evaluates the data, but it does not train or run models. This is done by [WildlifeTools](https://github.com/WildlifeDatasets/wildlife-tools), which works directly with the datasets of this package. This page identifies nyalas by the pretrained model [MegaDescriptor](https://huggingface.co/BVRA/MegaDescriptor-L-384): it extracts features of all images, matches the query images with a database of known images and evaluates the predictions.

WildlifeTools is installed by

```bash
pip install wildlife-tools
```

## Splitting the dataset

The dataset and its [segmentation masks](masks.md) are downloaded, loaded and [split](tutorial_splits.md) into the database of known images and the query images. The closed-set split puts every individual into both sets:

```python
from wildlife_datasets import metrics, splits
from wildlife_datasets.datasets import NyalaData

root = "data/NyalaData"
NyalaData.get_data(root)
NyalaData.download_masks()
dataset = NyalaData(root)

splitter = splits.ClosedSetSplit(0.8)
idx_database, idx_query = splitter.split(dataset.metadata)[0]
dataset_database = dataset.get_subset(idx_database)
dataset_query = dataset.get_subset(idx_query)
```

Images of unknown individuals are not included in the split.

## Preparing the images

Models need tensors instead of PIL images. The class `ImageDataset` from WildlifeTools wraps a dataset and applies a torchvision transform to its images:

```python
import torchvision.transforms as T
from wildlife_tools.data import ImageDataset

transform = T.Compose(
    [
        T.Resize([384, 384]),
        T.ToTensor(),
        T.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
    ]
)
database = ImageDataset(dataset_database, transform=transform)
query = ImageDataset(dataset_query, transform=transform)
```

## Identifying individuals

MegaDescriptor computes a feature vector for each image. Each query image is then assigned the identity of the most similar database image:

```python
import timm
from wildlife_tools.features import DeepFeatures
from wildlife_tools.inference import KnnClassifier
from wildlife_tools.similarity import CosineSimilarity

backbone = timm.create_model("hf-hub:BVRA/MegaDescriptor-L-384", num_classes=0, pretrained=True)
extractor = DeepFeatures(backbone, device="cuda")
features_database = extractor(database)
features_query = extractor(query)

similarity = CosineSimilarity()(features_query, features_database)
classifier = KnnClassifier(database_labels=database.labels_string, k=1)
y_pred = classifier(similarity)
```

## Evaluating the predictions

The [metrics](metrics.md) of WildlifeDatasets compare the predictions with the true identities. The balanced accuracy gives the same weight to all individuals:

```python
y_true = query.labels_string
print(round(metrics.accuracy(y_true, y_pred), 3))
print(round(metrics.balanced_accuracy(y_true, y_pred), 3))
```

```
0.395
0.314
```

## Using views

The images of NyalaData are not cropped, and the animals often cover only a part of the image. The [view](views.md) of the dataset is applied before the transform of `ImageDataset`, so the images can be cropped to the animal by `view="auto"`, which also removes the background. The following function repeats all steps above for any dataset:

```python
def evaluate(dataset) -> float:
    idx_database, idx_query = splitter.split(dataset.metadata)[0]
    database = ImageDataset(dataset.get_subset(idx_database), transform=transform)
    query = ImageDataset(dataset.get_subset(idx_query), transform=transform)

    similarity = CosineSimilarity()(extractor(query), extractor(database))
    classifier = KnnClassifier(database_labels=database.labels_string, k=1)
    y_pred = classifier(similarity)
    return metrics.balanced_accuracy(query.labels_string, y_pred)


print(round(evaluate(NyalaData(root)), 3))
print(round(evaluate(NyalaData(root, view="auto")), 3))
```

```
0.314
0.224
```

Removing the background decreases the balanced accuracy. The closed-set split is random, so query images often share the background with database images of the same individual, and the model partially identifies the background instead of the animal. Without the background, the model must rely on the animal itself. The evidence used by the model is measured by [CFR and SSI](cfr.md).

## Training and other methods

WildlifeTools also fine-tunes models, extracts local features, matches images by them and caches computed features, so that repeated runs compute only what is missing. These are described in the [WildlifeTools documentation](https://wildlifedatasets.github.io/wildlife-tools/).
