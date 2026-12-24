```python exec="true" session="run" keep_print="True"
from wildlife_datasets import datasets

def print_list(xs):
    for x in xs:
        print(x)

def print_list_red(xs):
    for x in xs:
        print(str(x)[8:-2])
```




# Recommended datasets

The package handles a large number of datasets. Even though it is possible to test developed methods on all these datasets, some combinations make more sense. We export several possible combinations as lists of dataset classes in `wildlife_datasets.datasets`. Before testing methods, the datasets need to be [downloaded](./tutorial_datasets.md#downloading-a-dataset). The notebook [datasets_overview](https://github.com/WildlifeDatasets/wildlife-datasets/blob/main/examples/datasets_overview.ipynb) shows how to create custom groups from the dataset summaries.


## Small datasets

We grouped all datasets whose download size is smaller than 1 GB. These are often cropped and can be used for relatively quick testing of developed methods. We recommend this group or its subset as a starting point.

```python exec="true" source="above" result="console" session="run"
datasets.names_small

print_list_red(datasets.names_small) # markdown-exec: hide
```

## Wild datasets

The wild datasets contain images of animals photographed in their natural habitat. They are usually the most difficult ones, because the images are often uncropped (bounding boxes are often provided though) and the animals are depicted from multiple poses and distances.

```python exec="true" source="above" result="console" session="run"
datasets.names_wild

print_list_red(datasets.names_wild) # markdown-exec: hide
```

## Transfer learning

The package handles multiple different datasets of the same or similar animal species. Then it is natural to train a method on one dataset and evaluate the performance on another dataset. 


### Sea turtles

There are multiple sea turtle datasets from different locations. For example, SeaTurtleID2022 (and its cropped version SeaTurtleIDHeads) contains loggerhead turtles, while ZindiTurtleRecall shows green turtles.

```python exec="true" source="above" result="console" session="run"
datasets.names_turtles

print_list_red(datasets.names_turtles) # markdown-exec: hide
```

### Cows

Multiple datasets show Friesian cows. While all these datasets besides `CowDataset` were captured at one place, they show the cows in different settings.

```python exec="true" source="above" result="console" session="run"
datasets.names_cows

print_list_red(datasets.names_cows) # markdown-exec: hide
```

### Dogs

Two datasets show images of various dog breeds.

```python exec="true" source="above" result="console" session="run"
datasets.names_dogs

print_list_red(datasets.names_dogs) # markdown-exec: hide
```

### Giraffes and zebras

There are four datasets with giraffes and zebras. GiraffeZebraID contains both giraffes and zebras and StripeSpotter is the oldest public wildlife dataset. The other two datasets pose certain issues, namely, Giraffes is automatically labelled by Hotspotter (there is no guarantee of the label correctness), SMALST does not depict real animals but generated images from 3D models (based on real animals). 

```python exec="true" source="above" result="console" session="run"
datasets.names_giraffes_zebras

print_list_red(datasets.names_giraffes_zebras) # markdown-exec: hide
```

### Primates

The datasets CTai, CZoo and MacaqueFaces are very similar, all containing a relatively low resolution head images of chimpanzees (CTai and CZoo) or macaques (MacaqueFaces). GorillaWatchWild and GorillaZooBerlin are a similar pair from the GorillaWatch project, using the same face/body crop format but showing different gorillas: one filmed in the wild, the other at Berlin Zoo. Train on GorillaWatchWild and evaluate on GorillaZooBerlin to test how well a model generalizes to a zoo setting.

```python exec="true" source="above" result="console" session="run"
datasets.names_primates

print_list_red(datasets.names_primates) # markdown-exec: hide
```

### Whales and dolphins

We group these relatively distant animals into one group because they can all be recognized by their fin shape. The group for transfer learning will probably be the most difficult because it contains various animals taken from various poses. BelugaID is a dataset of beluga whales taken from the top, while HumpbackWhaleID contains images of the tail fin of humpback whales. HappyWhale combines both these poses. NOAARightWhale is a dataset of right whales taken from a relatively large distance. The last two datasets do not depict whales. While NDD20 is a dataset of dolphins, WhaleSharkID is a dataset of whale sharks.

```python exec="true" source="above" result="console" session="run"
datasets.names_whales_dolphins

print_list_red(datasets.names_whales_dolphins) # markdown-exec: hide
```

### Other groups

The package exports more groups of datasets of the same animals:

```python exec="true" source="above" result="console" session="run"
groups = {
    "birds": datasets.names_birds,
    "fish": datasets.names_fish,
    "hyenas": datasets.names_hyenas,
    "insects": datasets.names_insect,
    "leopards": datasets.names_leopards,
}
for name, group in groups.items():
    print(name, [dataset_class.display_name() for dataset_class in group])
```

## Segmented datasets

For researchers interested in the role of segmentation, many datasets provide [segmentation masks](masks.md), which allow comparing segmented and non-segmented images. The [metadata table](metadata.md) shows which datasets have them. The masks for BalearicLizard, BirdIndividualID and SealID were derived from segmented images published by their authors, while SeaTurtleID2022 and SMALST contain original masks.

## Problematic datasets

There are a few datasets which we recommend not to use. AAUZebraFish is more of a tracking dataset. Drosophila contains a huge number of fly images extracted from videos. LionData contains only a few images of each lion; moreover, most of the images contain only a small part of the lion (such as an ear).
