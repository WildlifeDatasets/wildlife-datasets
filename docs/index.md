# 
![WildlifeDatasets overview](banner/banner.png)

WildlifeDatasets is an open-source toolkit for animal re-identification, the task of recognizing individual animals in images. It gives access to publicly available re-identification datasets through one unified interface, so that machine learning methods can be developed and evaluated on many datasets at once. Its highlights include:

- **65 datasets and 3 metadatasets** downloaded by one line and converted into a [unified format](dataset_format.md), including corrections of known labelling errors.
- **[Unified metadata](available_metadata.md)** such as dates, encounters and orientations, with the same column names in all datasets. They allow [realistic splits](metadata_importance.md), where the testing images come from different days or encounters than the training images.
- **Bounding boxes, [segmentation masks](masks.md) and [keypoints](keypoints.md)** through the same interface for all datasets, including masks generated for datasets which do not provide them.
- **Integration with [WildlifeTools](wildlife_tools.md)** to train and evaluate models such as [MegaDescriptor](https://huggingface.co/BVRA/MegaDescriptor-L-384) and [WildFusion](https://wildlifedatasets.github.io/wildlife-tools/wildfusion/), and to check with [CFR and SSI](cfr.md) whether they identify the animal or its background.
- **[Your own data](creating_datasets.md)** loaded from folders or a CSV file into the same format.


## Quick example

```python
from wildlife_datasets import datasets

datasets.MacaqueFaces.get_data("data/MacaqueFaces")
dataset = datasets.MacaqueFaces("data/MacaqueFaces")

dataset.metadata  # dataframe with one row per image
dataset[0].image  # first image
dataset[0].label  # its identity
dataset.plot_grid()  # grid of sample images
```

The [getting started](getting_started.md) page walks through this example in detail.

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

The datasets have their own licenses and publications, which are listed in the [dataset descriptions](datasets.md). You must cite the datasets you use.
