```python exec="true" session="keypoints"
import base64
import io
import json
import pprint

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.figure import Figure
from PIL import Image

from wildlife_datasets.datasets import CZoo

df = pd.read_csv("docs/csv/CZoo.csv")
df["keypoints"] = [
    {name: (np.float64(x), np.float64(y)) for name, (x, y) in json.loads(points).items()}
    for points in df["keypoints"]
]


def show(*images: Image.Image | Figure) -> None:
    html = '<div class="image-row">'
    for image in images:
        buffer = io.BytesIO()
        if isinstance(image, Figure):
            image.savefig(buffer, format="jpeg", bbox_inches="tight", dpi=100)
            plt.close(image)
        else:
            image.convert("RGB").save(buffer, format="JPEG", quality=85)
        data = base64.b64encode(buffer.getvalue()).decode()
        html += f'<img src="data:image/jpeg;base64,{data}">'
    html += "</div>"
    print(html)
```

# Keypoints

Keypoints are coordinates of named anatomical landmarks, such as the eyes, the nose or the tail. They can be used to normalize the pose of the animal, to crop specific body parts or to analyze the dataset. This page uses the faces of chimpanzees from CZoo.

![](images/keypoints.png){ width="250" }

## Loading keypoints

Keypoints are stored in the `keypoints` column of the dataframe and are loaded with the dataset:

```python
from wildlife_datasets.datasets import CZoo

CZoo.get_data("data/CZoo")
dataset = CZoo("data/CZoo")
```

```python exec="true" session="keypoints"
dataset = CZoo("docs/images/CZoo", df)
```

BrownBearHeads, CHIRP and Melops load keypoints only when created with `load_keypoints=True`:

```python
from wildlife_datasets.datasets import CHIRP

dataset = CHIRP("data/CHIRP", load_keypoints=True)
```

The [datasets with keypoints](#datasets-with-keypoints) are listed at the end of this page.

## Format

Each entry of the `keypoints` column is a dictionary which maps the name of a keypoint to its `(x, y)` coordinates in pixels of the original image. Only visible keypoints are stored, so different images may have different keys. Images without keypoints have a missing value.

```python exec="true" source="above" result="console" session="keypoints"
dataset.metadata["keypoints"].iloc[0]
print(pprint.pformat(dataset.metadata["keypoints"].iloc[0], sort_dicts=False))  # markdown-exec: hide
```

## Plotting keypoints

`plot_keypoints` plots the image at the given position with its keypoints. The figure at the top of this page was created by the second line:

```python exec="true" source="above" html="true" session="keypoints"
fig1 = dataset.plot_keypoints(0, color="yellow")
fig2 = dataset.plot_keypoints(0, color="yellow", show_names=False)
show(fig1, fig2)  # markdown-exec: hide
```

The keypoints are drawn into the original image and only then the dataset [view](views.md) is applied, so they stay on the animal when the image is cropped.

## Using the coordinates

The following function rotates a chimpanzee face so that the eyes are horizontal:

```python exec="true" source="above" html="true" session="keypoints"
import math


def align_eyes(image, points):
    x0, y0 = points["right_eye"]
    x1, y1 = points["left_eye"]
    angle = math.degrees(math.atan2(y1 - y0, x1 - x0))
    center = ((x0 + x1) / 2, (y0 + y1) / 2)
    return image.rotate(angle, center=center)


image = dataset[0].image
points = dataset.metadata["keypoints"].iloc[0]
aligned = align_eyes(image, points)
show(image, aligned)  # markdown-exec: hide
```

The notebook [keypoints](https://github.com/WildlifeDatasets/wildlife-datasets/blob/main/examples/keypoints.ipynb) shows the full example, including cropping the aligned faces.

## Datasets with keypoints

The following datasets provide keypoints. The value is the fraction of images with keypoints.

??? note "Datasets with keypoints"

    ```python exec="true"
    import pandas as pd

    table = pd.read_csv("docs/csv/metadata.csv", index_col="dataset")
    keypoints = table["keypoints"].dropna()

    print("| Dataset | Images with keypoints |")
    print("|---|---|")
    for name, value in keypoints.items():
        print(f"| {name} | {value:.0%} |")
    ```
