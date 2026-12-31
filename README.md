<p align="center">
  <a href="https://github.com/WildlifeDatasets/wildlife-datasets/actions/workflows/ci.yml"><img src="https://github.com/WildlifeDatasets/wildlife-datasets/actions/workflows/ci.yml/badge.svg" alt="WildlifeDatasets/wildlife-datasets CI"></a>
  <a href="https://clickpy.clickhouse.com/dashboard/wildlife-datasets"><img src="https://static.pepy.tech/badge/wildlife-datasets" alt="WildlifeDatasets Downloads"></a>
  <a href="https://github.com/WildlifeDatasets/wildlife-datasets/graphs/contributors"><img src="https://img.shields.io/github/contributors/WildlifeDatasets/wildlife-datasets" alt="GitHub contributors"></a>
  <a href="https://github.com/WildlifeDatasets/wildlife-datasets/stargazers"><img src="https://img.shields.io/github/stars/WildlifeDatasets/wildlife-datasets" alt="GitHub stars"></a>
  <a href="https://github.com/WildlifeDatasets/wildlife-datasets/blob/main/LICENSE"><img src="https://img.shields.io/github/license/WildlifeDatasets/wildlife-datasets" alt="License"></a>
</p>

<p align="center">
<img src="https://github.com/WildlifeDatasets/wildlife-datasets/raw/main/docs/resources/datasets-logo.png" alt="WildlifeDatasets" width="300">
</p>

<p align="center">
<b>65 animal re-identification datasets, one line to download, one format to use.</b>
</p>

<p align="center">
  <a href="https://wildlifedatasets.github.io/wildlife-datasets/">Documentation</a>
  ·
  <a href="https://wildlifedatasets.github.io/wildlife-datasets/summary_table/">Datasets</a>
  ·
  <a href="https://github.com/WildlifeDatasets/wildlife-datasets/tree/main/examples">Examples</a>
  ·
  <a href="https://github.com/WildlifeDatasets/wildlife-datasets/issues/new?assignees=aerodynamic-sauce-pan&labels=bug&projects=&template=bug_report.md&title=%5BBUG%5D">Report bug</a>
  ·
  <a href="mailto:wilddatasets@gmail.com">Email</a>
</p>

<p align="center">
<img src="https://github.com/WildlifeDatasets/wildlife-datasets/raw/main/docs/banner/banner.png" alt="WildlifeDatasets overview" width="100%">
</p>

## Why WildlifeDatasets

Identifying individual animals from photographs is central to wildlife monitoring, but the public datasets come in dozens of different formats. WildlifeDatasets turns them into one.

- **65 datasets and 3 metadatasets** downloaded by one line and converted into a [unified format](https://wildlifedatasets.github.io/wildlife-datasets/dataset_format/), including corrections of known labelling errors.
- **[Unified metadata](https://wildlifedatasets.github.io/wildlife-datasets/available_metadata/)** such as dates, encounters and orientations, with the same column names in all datasets. They allow [realistic splits](https://wildlifedatasets.github.io/wildlife-datasets/metadata_importance/), where the testing images come from different days or encounters than the training images.
- **Bounding boxes, [segmentation masks](https://wildlifedatasets.github.io/wildlife-datasets/masks/) and [keypoints](https://wildlifedatasets.github.io/wildlife-datasets/keypoints/)** through the same interface for all datasets, including masks generated for datasets which do not provide them.
- **Integration with [WildlifeTools](https://wildlifedatasets.github.io/wildlife-datasets/wildlife_tools/)** to train and evaluate models such as [MegaDescriptor](https://huggingface.co/BVRA/MegaDescriptor-L-384) and [WildFusion](https://wildlifedatasets.github.io/wildlife-tools/wildfusion/), and to check with [CFR and SSI](https://wildlifedatasets.github.io/wildlife-datasets/cfr/) whether they identify the animal or its background.
- **[Your own data](https://wildlifedatasets.github.io/wildlife-datasets/creating_datasets/)** loaded from folders or a CSV file into the same format.

<p align="center">
<img src="https://github.com/WildlifeDatasets/wildlife-datasets/raw/main/docs/images/mosaic.jpg" alt="Examples of animals in WildlifeDatasets" width="100%">
</p>

## Quick start

```bash
pip install wildlife-datasets
```

```python
from wildlife_datasets import splits
from wildlife_datasets.datasets import MacaqueFaces

MacaqueFaces.get_data("data/MacaqueFaces")
dataset = MacaqueFaces("data/MacaqueFaces")

dataset.metadata.head()  # one row per image with its identity and path
dataset[0].image  # the first image
dataset.plot_grid()  # a grid of sample images

splitter = splits.ClosedSetSplit(0.8)
idx_train, idx_test = splitter.split(dataset.metadata)[0]
```

The [getting started guide](https://wildlifedatasets.github.io/wildlife-datasets/getting_started/) continues from here, and the [examples](https://github.com/WildlifeDatasets/wildlife-datasets/tree/main/examples) show complete workflows.

## News

- **01/2027** Released version 1.1.0.
- **12/2026** Added [FinID20](https://wildlifedatasets.github.io/wildlife-datasets/datasets/#finid20) (killer whales).
- **10/2026** [Segmentation masks](https://wildlifedatasets.github.io/wildlife-datasets/masks/) for most datasets, either provided by the authors or generated by [Upadhyay et al. 2026](https://arxiv.org/abs/2611.06864).

## Our other projects

| <a href="https://github.com/WildlifeDatasets/wildlife-tools"><img src="https://github.com/WildlifeDatasets/wildlife-datasets/raw/main/docs/resources/tools-logo.png" alt="Wildlife tools" width="200"></a> | <a href="https://huggingface.co/BVRA/MegaDescriptor-L-384"><img src="https://github.com/WildlifeDatasets/wildlife-datasets/raw/main/docs/resources/megadescriptor-logo.png" alt="MegaDescriptor" width="200"></a> | <a href="https://www.kaggle.com/datasets/wildlifedatasets/wildlifereid-10k"><img src="https://github.com/WildlifeDatasets/wildlife-datasets/raw/main/docs/resources/wildlifereID10k-logo.png" alt="WildlifeReID-10k" width="200"></a> |
|:--------------:|:-----------:|:------------:|
| Training and inference of re&#x2011;identification models, [integrated](https://wildlifedatasets.github.io/wildlife-datasets/wildlife_tools/) with this package | Model for individual re&#x2011;identification trained on these datasets | Dataset for identification of individual animals |

## Contributing

WildlifeDatasets is a community effort. Do you know about a dataset which is not included? Post it to the [discussion forum](https://github.com/WildlifeDatasets/wildlife-datasets/discussions/6) or add it yourself as described in [adding datasets to the package](https://wildlifedatasets.github.io/wildlife-datasets/adding/).

## License

This project is freely available under the [GNU Affero General Public License v3.0 (AGPL-3.0)](LICENSE) for research, personal, and other AGPL-compliant use. For companies or individuals who want to use it without complying with the AGPL's obligations (e.g. inside a proprietary product or service), we may offer a separate commercial license by contacting [wilddatasets@gmail.com](mailto:wilddatasets@gmail.com).

This license covers the code in this repository only. It does not supersede the individual licenses of the datasets it can load or reference. If you use any dataset, you must separately comply with that dataset's own license and terms of use.

## Citation

If you use our package, please cite the [paper](https://openaccess.thecvf.com/content/WACV2024/html/Cermak_WildlifeDatasets_An_Open-Source_Toolkit_for_Animal_Re-Identification_WACV_2024_paper.html), which received the Best paper award at WACV 2024.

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
