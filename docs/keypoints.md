# Keypoints

Keypoints are coordinates of named anatomical landmarks, such as the eyes, the nose or the tail. They can be used to normalize the pose of the animal, to crop specific body parts or to analyze the dataset. This page uses the faces of chimpanzees from CZoo.

![](images/keypoints.png){ width="250" }

## Loading keypoints

Keypoints are stored in the `keypoints` column of the dataframe and are loaded with the dataset:

```python
from wildlife_datasets import datasets

dataset = datasets.CZoo("data/CZoo")
```

BrownBearHeads, CHIRP and Melops load keypoints only when created with `load_keypoints=True`:

```python
dataset = datasets.CHIRP("data/CHIRP", load_keypoints=True)
```

The [datasets with keypoints](#datasets-with-keypoints) are listed at the end of this page.

## Format

Each entry of the `keypoints` column is a dictionary which maps the name of a keypoint to its `(x, y)` coordinates in pixels of the original image. Only visible keypoints are stored, so different images may have different keys. Images without keypoints have a missing value.

```python
dataset.metadata["keypoints"].iloc[0]
```

```
{'right_eye': (np.float64(56.0), np.float64(260.0)),
 'left_eye': (np.float64(118.0), np.float64(225.0)),
 'mouth_center': (np.float64(125.0), np.float64(434.0)),
 'left_earlobe': (np.float64(270.0), np.float64(138.0))}
```

The names of keypoints differ between datasets. They refer to the animal, so `right_eye` is the right eye of the animal, which is usually on the left side of the image.

## Plotting keypoints

`plot_keypoints` plots the image at the given position with its keypoints. The figure at the top of this page was created by the second line:

```python
dataset.plot_keypoints(0)
dataset.plot_keypoints(0, show_names=False, color="yellow")
```

The keypoints are drawn into the original image and only then the dataset [view](views.md) is applied, so they stay on the animal when the image is cropped.

## Using the coordinates

The coordinates refer to the original image. When using them, load the image by `dataset.load_item(idx)`, which applies no view. The following function rotates a chimpanzee face so that the eyes are horizontal:

```python
import math


def align_eyes(image, points):
    x0, y0 = points["right_eye"]
    x1, y1 = points["left_eye"]
    angle = math.degrees(math.atan2(y1 - y0, x1 - x0))
    center = ((x0 + x1) / 2, (y0 + y1) / 2)
    return image.rotate(angle, center=center)


image = dataset.load_item(0).image
points = dataset.metadata["keypoints"].iloc[0]
aligned = align_eyes(image, points)
```

![](images/keypoints_aligned.png){ width="450" }

The notebook [keypoints](https://github.com/WildlifeDatasets/wildlife-datasets/blob/main/examples/keypoints.ipynb) shows the full example, including cropping the aligned faces.

## Datasets with keypoints

The following datasets provide keypoints. The value is the fraction of images with keypoints.

```python exec="true"
import pandas as pd

table = pd.read_csv("docs/csv/metadata.csv", index_col="dataset")
keypoints = table["keypoints"].dropna()

print("| Dataset | Images with keypoints |")
print("|---|---|")
for name, value in keypoints.items():
    print(f"| {name} | {value:.0%} |")
```
