# Installation

The installation of the package is simple by

```
pip install wildlife-datasets
```

## Kaggle setup

Many datasets are downloaded from Kaggle. To download them automatically, create a Kaggle API token as described in the Installation and Authentication sections of the [Kaggle API documentation](https://www.kaggle.com/docs/api).

Some datasets are distributed as Kaggle competitions: AnimalCLEF2025, AnimalCLEF2026, HappyWhale, HumpbackWhaleID and NOAARightWhale. They can be downloaded only after joining the competition and accepting its rules on its Kaggle page. Otherwise, the download fails.

When running the package in a Kaggle notebook, internet access must be enabled in the notebook settings. Kaggle enables it only for accounts verified by a phone number.

## Optional dependencies

Some datasets need additional packages for downloading or reading their files. They are installed by

```
pip install "wildlife-datasets[full]"
```

which adds:

- `gdown` for downloading datasets from Google Drive, such as IPanda50 or SMALST.
- `pillow-heif` for reading images in the HEIC format, used by CatIndividualImages.
- `python-docx` for reading metadata stored in Word documents.

Background inpainting of [segmentation masks](./masks.md#background-inpainting) needs another group of packages, installed by

```
pip install "wildlife-datasets[inpainting]"
```
