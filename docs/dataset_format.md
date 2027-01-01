```python exec="true" session="format"
import pprint

import pandas as pd

from wildlife_datasets import datasets

df = pd.read_csv("docs/csv/MacaqueFaces.csv")
df = df.drop("Unnamed: 0", axis=1)
pd.set_option("display.width", 200)
pd.set_option("display.max_columns", None)
```

# Dataset format

All datasets in WildlifeDatasets follow a common format, allowing users to work with different datasets through the same interface. This page is a reference of this format. Each dataset provides two main objects:

- `dataset.metadata` – a pandas DataFrame containing image paths, individual identities, and additional annotations, described in [metadata structure](#metadata-structure) and [optional columns](#optional-columns).
- `dataset.summary` – dataset-level metadata, including its source, license, and characteristics, described in [dataset-level summary](#dataset-level-summary).

The same format is used when [creating a dataset](creating_datasets.md) and when [adding datasets to the package](adding.md).

## Metadata structure

Each row in the metadata represents a sample of an individual animal. In most datasets, one sample corresponds to one image:

```python
from wildlife_datasets.datasets import MacaqueFaces

dataset = MacaqueFaces("data/MacaqueFaces")
metadata = dataset.metadata
metadata.head()
```

```python exec="true" result="console" session="format"
from wildlife_datasets.datasets import MacaqueFaces

dataset = MacaqueFaces("docs/images", df, check_files=False)
metadata = dataset.metadata
print(metadata.head())
```

### Required columns

The following three columns are available in every dataset.

| Column | Type | Description |
|---|---|---|
| `image_id` | `int` or `str` | Unique identifier of the sample within the dataset. |
| `identity` | `int` or `str` | Identity of the individual animal. |
| `path` | `str` | Path to the image relative to the dataset root directory. |

If an image contains multiple annotated animals, each animal is represented by a separate row with a unique `image_id` and the same `path`.

### Unknown identities

Some datasets contain images of animals whose individual identity is unknown. These samples are assigned a reserved identity label defined by the library.

```python exec="true" source="above" result="console" session="format"
MacaqueFaces.unknown_name
print(MacaqueFaces.unknown_name)  # markdown-exec: hide
```

Samples with an unknown identity should not be treated as belonging to the same individual. They may depict different individuals, including individuals already represented in the dataset. To select samples with known identities run:

```python exec="true" source="above" session="format"
metadata = dataset.metadata
known = metadata[metadata["identity"] != MacaqueFaces.unknown_name]
```

They can also be removed when the dataset is created by `remove_unknown=True`.

### Dataset statistics

Basic dataset statistics can be obtained directly from the metadata:

```python exec="true" source="above" result="console" session="format"
n_samples = len(metadata)
n_images = metadata["path"].nunique()
n_individuals = known["identity"].nunique()
n_unknown = len(metadata) - len(known)
print(f"{n_samples=}, {n_images=}, {n_individuals=}, {n_unknown=}")  # markdown-exec: hide
```

### Optional columns

Depending on the dataset, there is a variety of supporting information about the animal, the image, the acquisition conditions, or predefined dataset splits. The availability and completeness of optional columns vary between datasets. The [metadata table](available_metadata.md) compares them across all datasets. To inspect the available columns of one dataset run:

```python exec="true" source="above" result="console" session="format"
dataset.metadata.columns.tolist()
print(dataset.metadata.columns.tolist())  # markdown-exec: hide
```

#### Dates, encounters and orientations

Images of one individual taken shortly after each other are often almost identical. The following columns describe when and how the images were taken. The columns `date` and `encounter_id` are the basis of [realistic splits](metadata_importance.md).

| Column | Type | Description |
|---|---|---|
| `date` | `str` | Date and time of image acquisition. |
| `encounter_id` | `int` or `str` | Identifier of a sighting, encounter, or tracklet involving one individual. |
| `video` | `int` or `str` | Identifier of the source video. |
| `frame_number` | `int` | Index of the frame within the source video. |
| `orientation` | `str` | Viewpoint of the animal, such as `left`, `right`, `front`, `back`, `top`, `below`, or combinations such as `frontleft`. |

The column `encounter_id` is provided by the authors of some datasets. For other datasets, we create it from the available information. Depending on the dataset, one encounter contains all images of one individual:

- from one video,
- from one day,
- without a break over 30 minutes. In these datasets, images without a known time form one encounter for each individual and day.

The docstring of the method `create_catalogue` of each dataset specifies which case applies. The value is missing when the encounter cannot be determined, for example for unknown individuals. The encounters of one individual should be ordered by time, because the [encounter-proportion split](splits.md#encounter-proportion-split) puts those with lower `encounter_id` into the training set. This holds for most datasets, but not always when the identifiers were provided by the authors.

#### Annotations

Many datasets provide bounding boxes, segmentation masks, or keypoints. They are used by [views](views.md), [segmentation masks](masks.md) and [keypoints](keypoints.md).

| Column | Type | Description |
|---|---|---|
| `bbox` | `list[float]` | Bounding box in `[x, y, width, height]` format. |
| `segmentation` | `list[float]`, `str` or `dict` | Segmentation mask of the animal. |
| `keypoints` | `dict[str, tuple]` | Coordinates of named anatomical landmarks. |

#### Predefined splits

Some datasets provide predefined splits from their original publications. Typical values are `train`, `val`, and `test`, or `query` and `gallery` for re-identification and retrieval tasks. WildlifeDatasets also provides methods for constructing custom dataset splits, see [splits](splits.md#predefined-splits).

| Column | Type | Description |
|---|---|---|
| `split` | `str` | Predefined dataset split. |
| `split_*` | `str` | Additional predefined dataset splits. |

#### Other columns

Other columns describe the animal, the image, and the acquisition conditions.

??? note "All other columns"

    | Column | Type | Description |
    |---|---|---|
    | `species` | `str` | Species of the animal. |
    | `gender` | `str` | Sex of the individual. |
    | `age` | `float` | Age of the individual in years. |
    | `age_group` | `str` | Age category, such as `Juvenile` or `Adult`. |
    | `image_quality` | `int` | Image quality rating. A value of `1` represents the highest quality, with larger values indicating lower quality. The scale is dataset-specific. |
    | `capture_device` | `str` | Identifier of the capture device (e.g. camera or camera trap), or its model when individual devices are not distinguished. |
    | `location` | `str` | Name or identifier of the acquisition site or territory. |
    | `latitude` | `float` | Latitude of the acquisition location. |
    | `longitude` | `float` | Longitude of the acquisition location. |

## Dataset-level summary

In addition to the DataFrame, each dataset provides metadata describing the dataset as a whole. These fields are used in the [summary table](summary_table.md) and the [dataset descriptions](datasets.md).

```python exec="true" source="above" result="console" session="format"
dataset.summary
print(pprint.pformat(dataset.summary, sort_dicts=False))  # markdown-exec: hide
```

All dataset-level metadata fields are optional.

### Source and licensing

| Field | Description |
|---|---|
| `url` | Dataset website or source URL. |
| `cite` | Citation of the associated publication. |
| `year` | Publication year of the dataset. |
| `licenses` | Dataset license file. |
| `licenses_url` | URL of the dataset license file. |
| `original_dataset` | Whether the dataset is an original dataset rather than a collection of existing datasets. |

### Dataset composition

| Field | Description |
|---|---|
| `animals` | Scientific names of the species represented in the dataset. |
| `animals_simple` | Common names of the species represented in the dataset. |
| `n_images` | Number of images. |
| `n_images_identified` | Number of images with a known identity. |
| `n_individuals` | Number of individuals (without the unknown identity). |
| `size` | Size of the compressed dataset in MB. |

### Dataset characteristics

| Field | Description |
|---|---|
| `real_animals` | Whether the dataset depicts real rather than computer-generated animals. |
| `wild` | Whether the animals were photographed in a natural environment. |
| `clear_photos` | Whether the dataset contains quality-controlled images. |
| `pose` | Diversity of animal viewpoints, categorized as `single`, `double`, or `multiple`. |
| `unique_pattern` | Whether the animals exhibit distinctive visual features for individual identification, such as fur patterns or fin shapes. |
| `from_video` | Whether the images originate from video recordings. |
| `cropped` | Whether the distributed images are already cropped. |
| `span` | Time interval between the earliest and latest images. |
