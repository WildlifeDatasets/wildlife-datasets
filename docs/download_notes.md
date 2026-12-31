# Download notes and fixes

Some of the datasets require special treatment, such as a manual download, or their download or extraction works only on Linux. These are described below in the `Processing requirements` column. We also fixed labels in some datasets as described in the `Dataset modifications` column. The corrections can be switched off by `update_wrong_labels=False`, see [corrected labels](loading_datasets.md#corrected-labels).

Many datasets are stored on Kaggle and are marked as `Kaggle required`. Their automatic download needs a Kaggle account and an API token, see the [Kaggle setup](installation.md#kaggle-setup). A few Kaggle competitions additionally require accepting their terms on the competition website; these are described in [manual download and extracting](#manual-download-and-extracting).

## MetaDatasets

<div class="compact-table" markdown>

<!-- preprocessing-meta -->

</div>


## Datasets

<div class="compact-table" markdown>

<!-- preprocessing -->

</div>

## Manual download and extracting

### BrownBearHeads

The dataset is distributed as a prepared Kaggle reupload. The automatic download should work directly:

```python
datasets.BrownBearHeads.get_data("data/BrownBearHeads")
```

The downloaded dataset already contains a prepared `metadata.csv` together with reorganized image paths, so the loader reads the catalogue directly without reconstructing it from the original raw split CSV files.

### BirdIndividualID

The dataset is stored on [Google drive](https://drive.google.com/uc?id=1YT4w8yF44D-y9kdzgF38z2uYbHfpiDOA) but needs to be downloaded manually due to its size. After downloading it, place it into folder ``BirdIndividualID'' and run

```python
datasets.BirdIndividualID.extract("data/BirdIndividualID")
```

to extract it.

### BristolGorillas2020

Download it manually from its [webpage](https://data.bris.ac.uk/data/dataset/jf0859kboy8k2ufv60dqeb2t8). The automatic download is disabled because the server fails to provide a part of the archive. Then either extract it manually or call

```python
datasets.BristolGorillas2020.extract("data/BristolGorillas2020")
```

### CHIRP

CHIRP cannot be downloaded without a browser. Go to their [download website](https://doi.org/10.17617/3.GVO4LG), download `ReID.zip` and place it into folder `data/CHIRP`. Then run

```python
datasets.CHIRP.extract("data/CHIRP")
```

### ELPephants

The dataset is stored [privately](https://inf-cv.uni-jena.de/home/research/datasets/elpephants/) and needs to acknowledge license terms before downloading. After doing so, extract it manually or run

```python
datasets.ELPephants.extract("data/ELPephants")
```

### HappyWhale

Go to the [competition website](https://www.kaggle.com/competitions/happy-whale-and-dolphin), the Data tab and agree with terms.

### HumpbackWhaleID

Go to the [competition website](https://www.kaggle.com/competitions/humpback-whale-identification), the Data tab and agree with terms.

### IPanda50

IPanda50 may fail to download files because of Google Drive quotas. If this happens, download three zip files manually as described in this [GitHub repository](https://github.com/iPandaDateset/iPanda-50). Then either extract them manually or run

```python
datasets.IPanda50.extract("data/IPanda50")
```

### MPDD

The dataset is does not have a permanent URL. Download it [manually](https://data.mendeley.com/datasets/v5j6m8dzhv/1). After doing so, extract it manually or run

```python
datasets.MPDD.extract("data/MPDD")
```

### NDD20

The dataset is does not have a permanent URL. Download it [manually](https://doi.org/10.25405/data.ncl.c.4982342). After doing so, extract it manually or run

```python
datasets.NDD20v2.extract("data/NDD20")
```

### NOAARightWhale

Go to the [competition website](https://www.kaggle.com/c/noaa-right-whale-recognition), the Data tab and agree with terms.

### SealID

SealID cannot be downloaded without a browser. Go to their [download website](https://doi.org/10.23729/0f4a3296-3b10-40c8-9ad3-0cf00a5a4a53) and click the Data tab. Then either click the Download button, place the downloaded archive `22b5191e-f24b-4457-93d3-95797c900fc0_*.zip` into folder `data/SealID` and run

```python
datasets.SealID.extract("data/SealID")
```

or click the three dots next to the Download button, copy the one-time `URL` link and run

```python
url = ""  # Paste the URL here
datasets.SealID.get_data("data/SealID", url=url)
```

### SMALST

The dataset fails to download automatically. Download it [manually](https://drive.google.com/open?id=1yVy4--M4CNfE5x9wUr1QBmAXEcWb6PWF). After doing so, extract it manually or run

```python
datasets.SMALST.extract("data/SMALST")
```

### StripeSpotter

Extracting works only on Linux. Use

```python
datasets.StripeSpotter.download("data/StripeSpotter")
```

to download the dataset and then extract it manually.

## Dataset modifications

### BirdIndividualID

We removed images containing multiple birds, where it not indicated which bird is which. We also removed a few cropped images due to different folder structure.

### CTai

There were several misspelled labels, which we corrected. Mainly the correct forms read Akrouba (instead of Akouba), Fredy (Freddy), Ibrahim (Ibrahiim), Lilou (Liliou), Wapi (Wapii) and Woodstock (Woodstiock). Also the identity Adult was not a proper identity and we replaced it with `self.unknown_name`.

### Cows2021

We ignored all images not in the `Identification` folder because they were focused on detection. We also ignored all images in the `Identification/Train` because some folders contained images of different individuals.

We merged identity 105 into 29 and 164 into 148 as they depicted the same individuals. We performed the following correction:

| Image name | Old identity | New identity |
|:-----|:-----|:-----|
| image_0001226_2020-02-11_12-43-7_roi_001.jpg | 137 | 107 | 

### Drosophila

We removed a few images due to different folder structure.

### FriesianCattle2015

Images in the folder `Cows-training` were removed as they are identical to images in the folder `Cows-testing`. 

Multiple individuals were removed as the images are copies of images of different individuals. Namely we removed 19 (duplicate of 15), 20 (18), 21 (17), 22 (16), 23 (11), 24 (14), 25 (13), 26 (12), 27 (11), 28 (13), 29 (12), 31 (17), 32 (16), 33 (18) and 37 (30).

### HappyWhale

We fixed the typos in species bottlenose_dolpin and kiler_whale.

### HumpbackWhaleID

We replaced the `new_whale` by `self.unknown_name`.

### IPanda50

We renamed imaged containing non-ASCII characters.

### LeopardID2022

We replaced the `____` by `self.unknown_name`.
