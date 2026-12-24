# 
![WildlifeDatasets overview](banner/banner.png)

WildlifeDatasets is an open-source toolkit for animal re-identification, the task of recognizing individual animals in images. It gives access to publicly available re-identification datasets through one unified interface, so that machine learning methods can be developed and evaluated on many datasets at once.

```python exec="true"
from wildlife_datasets import datasets

names_not_counted = ["SeaTurtleIDHeads", "TurtlesOfSMSRC"]

n_datasets = 0
n_metadatasets = 0
for dataset_class in datasets.names_all:
    if dataset_class.display_name() in names_not_counted:
        continue
    if dataset_class.summary["original_dataset"]:
        n_datasets += 1
    else:
        n_metadatasets += 1

print(f"The package contains {n_datasets} publicly available re-identification datasets and {n_metadatasets} metadatasets combining them. They are listed in the [overview of datasets](datasets/).")
```

The package provides:

- automatic download of most datasets and conversion into a [unified format](dataframe.md), including corrections of known labelling errors,
- access to bounding boxes, [segmentation masks](masks.md) and [keypoints](keypoints.md) through the same interface for all datasets,
- [splits](tutorial_splits.md) into training and testing sets, including open-set and time-aware splits,
- [evaluation metrics](metrics.md) for closed-set and open-set re-identification and for [shortcut learning](cfr.md).

## Quick example

```python
from wildlife_datasets import datasets

datasets.MacaqueFaces.get_data("data/MacaqueFaces")
dataset = datasets.MacaqueFaces("data/MacaqueFaces")

dataset.df          # dataframe with one row per image
dataset[0].image    # first image
dataset[0].label    # its identity
dataset.plot_grid() # grid of sample images
```

The [getting started](tutorial_datasets.md) page walks through this example in detail.

## Where to go next

- [Installation](installation.md) describes the installation and the Kaggle setup needed by many datasets.
- [Overview of datasets](datasets.md) lists all datasets with their characteristics and sample images.
- [Loading datasets](wildlife_dataset.md) describes the arguments of datasets and how to load them quickly.
- [Using your own images](own_images.md) shows how to load images which are not part of the package.
- [Adding new datasets](adding.md) explains how to contribute a new dataset.

## Related projects

WildlifeDatasets is used together with [WildlifeTools](https://github.com/WildlifeDatasets/wildlife-tools), which provides tools for training and evaluating re-identification models. WildlifeTools was used to train the [MegaDescriptor](https://huggingface.co/BVRA/MegaDescriptor-L-384) foundation model for animal re-identification and to create [WildFusion](https://wildlifedatasets.github.io/wildlife-tools/wildfusion/).

The [WildlifeReID-10k](https://www.kaggle.com/datasets/wildlifedatasets/wildlifereid-10k) dataset, built from datasets in this package, contains more than 140,000 images of 10,000 individual animals.

## Citation

If you use the package, please cite the [paper](https://openaccess.thecvf.com/content/WACV2024/html/Cermak_WildlifeDatasets_An_Open-Source_Toolkit_for_Animal_Re-Identification_WACV_2024_paper.html):

```
@InProceedings{Cermak_2024_WACV,
    author    = {{\v{C}}erm{\'a}k, Vojt{\v{e}}ch and Picek, Lukas and Adam, Luk{\'a}{\v{s}} and Papafitsoros, Kostas},
    title     = {{WildlifeDatasets: An open-source toolkit for animal re-identification}},
    booktitle = {2024 IEEE/CVF Winter Conference on Applications of Computer Vision (WACV)},
    pages     = {5941--5951},
    year      = {2024},
    organization={IEEE}
}
```

The datasets have their own licenses and publications, which are listed in the [overview of datasets](datasets.md). Please cite the datasets you use.
