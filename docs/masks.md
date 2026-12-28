```python exec="true" session="masks"
import base64
import io

import numpy as np
import pandas as pd
from PIL import Image

from wildlife_datasets.datasets import NyalaData

root = "docs/images/NyalaData"
df = pd.read_csv("docs/csv/NyalaData.csv")


def show(*images: Image.Image | np.ndarray) -> None:
    html = '<div class="image-row">'
    for image in images:
        buffer = io.BytesIO()
        if isinstance(image, np.ndarray):
            Image.fromarray(image).save(buffer, format="PNG")
            data_type = "png"
        else:
            image.convert("RGB").save(buffer, format="JPEG", quality=85)
            data_type = "jpeg"
        data = base64.b64encode(buffer.getvalue()).decode()
        html += f'<img src="data:image/{data_type};base64,{data}">'
    html += "</div>"
    print(html)
```

# Segmentation masks

Segmentation masks separate animals from their surroundings. They are used to remove the background by [views](views.md), to apply image augmentations, or to evaluate whether identification models rely on the animal itself or contextual information.

![](images/masks.png)

The library supports both original dataset annotations and a collection of generated segmentation masks, developed as part of [Upadhyay et al. 2026](https://arxiv.org/abs/2611.06864). Both sources are accessible through the same interface, making it easy to work with masks across datasets.

## Loading masks

Original masks are part of the dataset and are always loaded. Generated masks are downloaded by `download_masks()` and then used automatically. `has_generated_masks()` checks whether the dataset has any:

```python
from wildlife_datasets.datasets import NyalaData

root = "data/NyalaData"
NyalaData.get_data(root)
if NyalaData.has_generated_masks():
    NyalaData.download_masks()

dataset = NyalaData(root)
```

```python exec="true" session="masks"
dataset = NyalaData(root, df)
```

The generated masks are stored in the Hugging Face cache and not in `root`. Calling `download_masks()` again downloads updated masks if there are any. Downloading the masks of one dataset does not change the masks of other datasets. If an image has an original mask, it is always preferred to the generated one.

A specific version of the masks can be downloaded by passing a branch, tag or commit hash of the repository with the masks. The masks are then loaded from this version until they are downloaded again:

```python
NyalaData.download_masks(revision="07cd2a5f2f8a1418651b775667bffd404598eb46")
```

The newest masks of all datasets can be downloaded at once. This replaces the versions downloaded before, including those chosen by `revision`:

```python
from wildlife_datasets import datasets

datasets.download_all_masks()
```

The generated masks of a dataset can be switched off again, so that the dataset loads only with its original masks:

```python
from wildlife_datasets.datasets.core.masks import MaskReader

MaskReader.delete(NyalaData.masks_url)
```

The files stay in the Hugging Face cache, because they may be shared with other versions of the masks. Calling `download_masks()` switches the masks on again.

!!! note

    The generated masks are predictions of [SAM3](https://github.com/facebookresearch/sam3) and were not all manually verified. Some of them may be imprecise or select a wrong animal. The masks for BalearicLizard, BirdIndividualID and SealID were instead derived from the segmented images provided by the dataset authors.

## Accessing masks

Images and their segmentation masks are accessed through the dataset item:

```python exec="true" source="above" html="true" session="masks"
item = dataset[0]

image = item.image
mask = item.mask
show(image, mask)  # markdown-exec: hide
```

The image is returned as an RGB PIL image, while the mask is a Boolean NumPy array with the same height and width. Pixels belonging to the animal are marked `True`, and background pixels are marked `False`. If a segmentation mask is unavailable, `item.mask` returns `None`. Depending on the dataset, masks may cover the entire animal or only a specific body part.

To only select images with available masks, use `has_mask()`:

```python exec="true" source="above" session="masks"
positions = [i for i in range(len(dataset)) if dataset.has_mask(i)]
item = dataset[positions[0]]
```

## Removing the background

The images in the figure above are created by the methods of the item:

```python exec="true" source="above" html="true" session="masks"
foreground = item.foreground().image
background = item.background().image
silhouette = item.silhouette().image
show(foreground, background, silhouette)  # markdown-exec: hide
```

The same names can be passed as [`view`](views.md), so that they are applied to every loaded item:

```python
dataset = NyalaData(root, view="foreground_crop")
dataset[0]
```

```python exec="true" html="true" session="masks"
dataset_view = NyalaData(root, df, view="foreground_crop")
show(dataset_view[0].image)
```

All views, their fill color and the transformations of images together with their masks are described in [images and views](views.md). The notebook [masks](https://github.com/WildlifeDatasets/wildlife-datasets/blob/main/examples/masks.ipynb) shows all of this in one example, including custom backgrounds and images without masks.

## Background inpainting

Removing an animal with a constant color leaves an artificial region in the image. For applications requiring a more natural background, WildlifeDatasets provides an optional inpainting interface based on [Moebius (ECCV 2026)](https://arxiv.org/abs/2606.19195), which reconstructs the scene behind the animal. First, install the additional dependencies:

```bash
pip install "wildlife-datasets[inpainting]"
```

Then initialize the background filler and apply it to a dataset item:

```python
from wildlife_datasets import preparation

fill = preparation.MoebiusBackgroundFill(num_inference_steps=10)

background = fill(item, seed=42)
```

```python exec="true" html="true" session="masks"
show(Image.open("docs/images/inpainting.jpg"))
```

The filler uses the image and its segmentation mask to reconstruct the region occupied by the animal. It returns an RGB PIL image at the original resolution, preserving pixels outside the expanded mask.

The model is downloaded automatically on first use and cached locally. It is loaded once and reused for subsequent images. On Apple Silicon, Core ML acceleration is used automatically.

Additional options include `num_inference_steps`, `guidance_scale`, and `mask_dilation`. Increasing the number of inference steps (e.g., to 20) allows more sampling at the cost of longer processing times.

!!! warning

    Inpainting can introduce artificial objects or textures, so generated backgrounds should be inspected before use. Unlike the constant-fill views used in standard [CFR and SSI evaluation](cfr.md), inpainted backgrounds contain generated visual information and should be treated as a separate experimental condition.
