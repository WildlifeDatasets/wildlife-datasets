# Segmentation Masks

WildlifeDatasets provides segmentation masks that separate animals from their surroundings. 
These masks can be used to generate foreground and background views, apply image augmentations, or evaluate whether identification models rely on the animal itself or contextual information.

The library supports both original dataset annotations and collection of generated segmentation masks, developed as part of [Upadhyay et al. 2026](https://arxiv.org/abs/2611.06864). 
Both sources are accessible through the same interface, making it easy to work with masks across datasets.

## Loading Segmentation Masks

Original masks are part of the dataset and are always loaded. Generated masks are downloaded by `download_masks()` and then used automatically:

```python
from wildlife_datasets import datasets

root = "data/NyalaData"
datasets.NyalaData.get_data(root)
datasets.NyalaData.download_masks()

dataset = datasets.NyalaData(root)
```

If the images are already downloaded, only `download_masks()` is needed. The generated masks are stored in the Hugging Face cache and not in `root`. Calling `download_masks()` again downloads updated masks if there are any. Downloading the masks of one dataset does not change the masks of other datasets.

The generated masks of all datasets can be downloaded at once:

```python
datasets.download_all_masks()
```

A specific version of the masks can be downloaded by passing a branch, tag or commit hash of the repository with the masks. The masks are then loaded from this version until they are downloaded again:

```python
datasets.NyalaData.download_masks(revision="07cd2a5f2f8a1418651b775667bffd404598eb46")
```

`datasets.download_all_masks()` downloads the newest masks of all datasets. It replaces the versions downloaded before, including those chosen by `revision`.

The generated masks of a dataset can be switched off again, so that the dataset loads only with its original masks:

```python
from wildlife_datasets.datasets.core.masks import MaskReader

MaskReader.delete(datasets.NyalaData.masks_url)
```

The files stay in the Hugging Face cache, because they may be shared with other versions of the masks. Calling `download_masks()` switches the masks on again.

If an image has an original mask, it is always preferred to the generated one.
The [metadata table](metadata.md) shows which datasets have original and generated masks.

> **Note**: The generated masks are predictions of [SAM3](https://github.com/facebookresearch/sam3) and were not all manually verified. Some of them may be imprecise or select a wrong animal.
> The masks for BalearicLizard, BirdIndividualID and SealID were instead derived from the segmented images provided by the dataset authors.

## Accessing Segmentation Masks

Once the dataset is loaded, images and their corresponding segmentation masks can be accessed directly:

```python
item = dataset[0]

image = item.image
mask = item.mask
```

The image is returned as an RGB PIL image, while the mask is a Boolean NumPy array with the same height and width. 
Pixels belonging to the animal are marked `True`, and background pixels are marked `False`.
If a segmentation mask is unavailable, `item.mask` returns `None`. 

> **Note**: Depending on the dataset, masks may cover the entire animal or only a specific body part.

## Accessing Images with Masks

To only select images with available masks, use `has_mask()`:

```python
positions = [i for i in range(len(dataset)) if dataset.has_mask(i)]
item = dataset[positions[0]]
```

> **Note**: `dataset[i]` always returns an item. If `view` is set, for example `view="foreground_crop"`, it is applied to the image and the mask together, so they stay aligned.

## Generating Image Views

Segmentation masks can be used to isolate the animal, remove it from the scene, or extract its silhouette. WildlifeDatasets provides these views directly through the dataset item:

```python
foreground = item.foreground().image
background = item.background().image
silhouette = item.silhouette().image
```

| Method | Description |
|---|---|
| `.foreground()` | Animal foreground with the background removed. |
| `.background()` | Background with the animal removed. |
| `.silhouette()` | Black silhouette of the animal. |
| `.foreground_crop()` | Same as `.foreground()`, cropped to the mask. |
| `.background_crop()` | Same as `.background()`, cropped to the mask. |
| `.cfr_views` | Dictionary containing the full, foreground, shortcut, and silhouette views. |

The methods return a new item with the transformed image and mask, so they can be chained. Removed regions are replaced with a neutral color corresponding to the ImageNet RGB mean `(123, 116, 103)`. A different color can be set by `fill`, for example `item.foreground(fill=(0, 0, 0))`. Images without a mask are returned unchanged.

The same names can be passed as `view`, so that the view is applied to every loaded item:

```python
dataset = datasets.NyalaData(root, view="foreground_crop")
```

For [CFR and SSI evaluation](cfr.md), all four views can be accessed together. The shortcut view is the same as `.background()`. Since the views would be the same as the full image, images without a mask raise an error here:

```python
views = item.cfr_views

full = views["full"]
foreground = views["foreground"]
shortcut = views["shortcut"]
silhouette = views["silhouette"]
```

> **Note:** that removing the animal leaves its outline visible in the background view. The silhouette view allows this shape information to be evaluated separately.

## Using Masks for Image Augmentation

Segmentation masks can also be used to create custom image augmentations. For example, the following code replaces the background with white while preserving the animal:

```python
import numpy as np
from PIL import Image

image = item.image
mask = item.mask

pixels = np.asarray(image).copy()
pixels[~mask] = [255, 255, 255]

augmented_image = Image.fromarray(pixels)
```

When applying spatial transformations, such as flipping, cropping, or rotating, the same transformation should be applied to both the image and its mask.
For example, to flip both horizontally:

```python
from PIL import ImageOps

flipped_image = ImageOps.mirror(image)
flipped_mask = np.fliplr(mask).copy()
```

Views passed to the dataset are limited to the built-in names. Custom transformations are applied to the loaded item, or in [WildlifeTools](https://github.com/WildlifeDatasets/wildlife-tools) when training.

When resizing masks, use nearest-neighbor interpolation to preserve their binary values.

## Background Inpainting

Removing an animal with a constant color leaves an artificial region in the image. 
For applications requiring a more natural background, WildlifeDatasets provides an optional inpainting interface based on [Moebius (ECCV 2026)](https://arxiv.org/abs/2606.19195), which reconstructs the scene behind the animal.
First, install the additional dependencies:

```bash
pip install "wildlife-datasets[inpainting]"
```

Then initialize the background filler and apply it to a dataset item:

```python
from wildlife_datasets import preparation

fill = preparation.MoebiusBackgroundFill(num_inference_steps=10)

background = fill(item, seed=42)
background.save("background.png")
```

The filler uses the image and its segmentation mask to reconstruct the region occupied by the animal. 
It returns an RGB PIL image at the original resolution, preserving pixels outside the expanded mask.

The model is downloaded automatically on first use and cached locally. 
It is loaded once and reused for subsequent images. On Apple Silicon, Core ML acceleration is used automatically.

Additional options include `num_inference_steps`, `guidance_scale`, and `mask_dilation`. 
Increasing the number of inference steps (e.g., to 20) allows more sampling at the cost of longer processing times.

> **Note:** Inpainting can introduce artificial objects or textures, so generated backgrounds should be inspected before use. 
> Unlike the constant-fill views used in standard [CFR and SSI evaluation](cfr.md), inpainted backgrounds contain generated visual information and should be treated as a separate experimental condition.