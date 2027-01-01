# Installation

The installation of the package is simple by

```
pip install wildlife-datasets
```

## Kaggle setup

Many datasets are downloaded from Kaggle. To use them, create a Kaggle API token as described in the Installation and Authentication sections of the [Kaggle API documentation](https://www.kaggle.com/docs/api). Some datasets are distributed as Kaggle competitions. They can be downloaded only after joining the competition and accepting its rules on its Kaggle page.

## Optional dependencies

Some datasets need additional packages for downloading or reading their files. They are installed by

```
pip install "wildlife-datasets[full]"
```

Background inpainting of [segmentation masks](./masks.md#background-inpainting) needs another group of packages, installed by

```
pip install "wildlife-datasets[inpainting]"
```
