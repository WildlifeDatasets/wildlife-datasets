# Dataset format

All datasets in WildlifeDatasets follow a common format, allowing users to work with different datasets through the same interface. This page is a reference of this format. Each dataset provides two main objects:

- `dataset.metadata` – a pandas DataFrame containing image paths, individual identities, and additional annotations, described in [DataFrame structure](#dataframe-structure) and [optional columns](#optional-columns).
- `dataset.summary` – dataset-level metadata, including its source, license, and characteristics, described in [dataset-level metadata](#dataset-level-metadata).

The same format is used for [your own images](own_images.md) and for [new datasets](adding.md). To inspect the MacaqueFaces dataset, just run:

```python
from wildlife_datasets import datasets

dataset = datasets.MacaqueFaces("data/MacaqueFaces")
dataset.metadata.head()
```

## DataFrame structure

Each row in the DataFrame represents a sample of an individual animal. In most datasets, one sample corresponds to one image.
A simple dataset containing five images of three individuals may look as follows:

| image_id | identity | path |
|---|---|---|
| 0 | A | images/001.jpg |
| 1 | A | images/002.jpg |
| 2 | B | images/003.jpg |
| 3 | C | images/004.jpg |
| 4 | C | images/005.jpg |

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

```python exec="true" source="above" result="console"
from wildlife_datasets import datasets

print(datasets.WildlifeDataset.unknown_name)
```

Samples with an unknown identity should not be treated as belonging to the same individual. They may depict different individuals, including individuals already represented in the dataset.
To select samples with known identities run:

```python
df = dataset.metadata
known = df[df["identity"] != datasets.WildlifeDataset.unknown_name]
```

They can also be removed when the dataset is created by `remove_unknown=True`, see [loading datasets](wildlife_dataset.md#looking-at-the-metadata).

### Dataset statistics

Basic dataset statistics can be obtained directly from the DataFrame.

```python
df = dataset.metadata
known = df[df["identity"] != datasets.WildlifeDataset.unknown_name]

n_samples = len(df)
n_images = df["path"].nunique()
n_individuals = known["identity"].nunique()
n_unknown = len(df) - len(known)
```

_Note that the number of samples, images, and individuals may differ._

## Optional columns

Depending on the dataset, there is a variety of supporting information about the animal, the image, the acquisition conditions, or predefined dataset splits. The availability and completeness of optional columns vary between datasets. The [metadata table](metadata.md) compares them across all datasets. To inspect the available columns of one dataset run:

```python
dataset.metadata.columns.tolist()
```

To calculate the proportion of samples with non-missing values in each column:

```python
dataset.metadata.notna().mean()
```

Datasets may also contain additional dataset-specific columns that preserve information from the original annotations.

### Animal attributes

| Column | Type | Description |
|---|---|---|
| `species` | `str` | Species of the animal. |
| `gender` | `str` | Sex of the individual. |
| `age` | `float` | Age of the individual in years. |
| `age_group` | `str` | Age category, such as `Juvenile` or `Adult`. |

### Image attributes

| Column | Type | Description |
|---|---|---|
| `orientation` | `str` | Viewpoint of the animal, such as `left`, `right`, `front`, `back`, `top`, `below`, or combinations such as `frontleft`. |
| `image_quality` | `int` | Image quality rating. A value of `1` represents the highest quality, with larger values indicating lower quality. The scale is dataset-specific. |

### Acquisition information

| Column | Type | Description |
|---|---|---|
| `date` | `str` | Date and time of image acquisition. |
| `capture_device` | `str` | Identifier of the capture device (e.g. camera or camera trap), or its model when individual devices are not distinguished. |
| `location` | `str` | Name or identifier of the acquisition site or territory. |
| `latitude` | `float` | Latitude of the acquisition location. |
| `longitude` | `float` | Longitude of the acquisition location. |
| `video` | `int` or `str` | Identifier of the source video. |
| `frame_number` | `int` | Index of the frame within the source video. |
| `encounter_id` | `int` or `str` | Identifier of a sighting, encounter, or tracklet involving one individual. |

The preferred date format is `YYYY-MM-DD HH:MM:SS`, or `YYYY-MM-DD` when the time is unknown. Other formats are accepted if they can be parsed by `pandas.to_datetime()`.

Samples sharing an `encounter_id` depict the same individual during the same encounter.

### Dataset splits

Some datasets provide predefined splits from their original publications.

| Column | Type | Description |
|---|---|---|
| `split` | `str` | Predefined dataset split. |
| `split_*` | `str` | Additional predefined dataset splits. |

Typical values are `train`, `val`, and `test`, or `query` and `gallery` for re-identification and retrieval tasks. WildlifeDatasets also provides methods for constructing custom dataset splits, see [splits](tutorial_splits.md#predefined-splits).

### Spatial annotations

Many datasets provide bounding boxes, segmentation masks, or keypoints.

| Column | Type | Description |
|---|---|---|
| `bbox` | `list[float]` | Bounding box in `[x, y, width, height]` format. |
| `segmentation` | `list[float]`, `str` or `dict` | Segmentation mask of the animal. |
| `keypoints` | `dict[str, tuple]` | Coordinates of named anatomical landmarks. |

They are used by [views](views.md), [segmentation masks](masks.md) and [keypoints](keypoints.md).

## Dataset-level metadata

In addition to the DataFrame, each dataset provides metadata describing the dataset as a whole. These fields are used in the [summary table](summary.md) and the [dataset descriptions](datasets.md).

```python
dataset.summary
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
