# Segmentation masks

Segmentation masks separate animals from their surroundings. They are used to remove the background by [views](views.md), to apply image augmentations, or to evaluate whether identification models rely on the animal itself or contextual information.

![](images/masks.png)

The library supports both original dataset annotations and a collection of generated segmentation masks, developed as part of [Upadhyay et al. 2026](https://arxiv.org/abs/2611.06864). Both sources are accessible through the same interface, making it easy to work with masks across datasets. The [metadata table](metadata.md) shows which datasets have original and generated masks.

## Loading masks

Original masks are part of the dataset and are always loaded. Generated masks are downloaded by `download_masks()` and then used automatically:

```python
from wildlife_datasets import datasets

root = "data/NyalaData"
datasets.NyalaData.get_data(root)
datasets.NyalaData.download_masks()

dataset = datasets.NyalaData(root)
```

If the images are already downloaded, only `download_masks()` is needed. The generated masks are stored in the Hugging Face cache and not in `root`. Calling `download_masks()` again downloads updated masks if there are any. If an image has an original mask, it is always preferred to the generated one.

!!! note

    The generated masks are predictions of [SAM3](https://github.com/facebookresearch/sam3) and were not all manually verified. Some of them may be imprecise or select a wrong animal. The masks for BalearicLizard, BirdIndividualID and SealID were instead derived from the segmented images provided by the dataset authors.

## Accessing masks

Images and their segmentation masks are accessed through the dataset item:

```python
item = dataset[0]

image = item.image
mask = item.mask
```

The image is returned as an RGB PIL image, while the mask is a Boolean NumPy array with the same height and width. Pixels belonging to the animal are marked `True`, and background pixels are marked `False`. If a segmentation mask is unavailable, `item.mask` returns `None`. Depending on the dataset, masks may cover the entire animal or only a specific body part.

To only select images with available masks, use `has_mask()`:

```python
positions = [i for i in range(len(dataset)) if dataset.has_mask(i)]
item = dataset[positions[0]]
```

`dataset[i]` always returns an item. If `view` is set, for example `view="foreground_crop"`, it is applied to the image and the mask together, so they stay aligned.

## Removing the background

The images in the figure above are created by the methods of the item:

```python
foreground = item.foreground().image
background = item.background().image
silhouette = item.silhouette().image
```

The same names can be passed as [`view`](views.md), so that they are applied to every loaded item:

```python
dataset = datasets.NyalaData(root, view="foreground_crop")
```

All views, their fill color and the transformations of images together with their masks are described in [images and views](views.md).

## Views for CFR and SSI

For [CFR and SSI evaluation](cfr.md), the full, foreground, shortcut, and silhouette views can be accessed together by `item.cfr_views`. The shortcut view is the same as `.background()`. Since the views would be the same as the full image, images without a mask raise an error here:

```python
views = item.cfr_views

full = views["full"]
foreground = views["foreground"]
shortcut = views["shortcut"]
silhouette = views["silhouette"]
```

Removing the animal leaves its outline visible in the background view. The silhouette view allows this shape information to be evaluated separately.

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
background.save("background.png")
```

The filler uses the image and its segmentation mask to reconstruct the region occupied by the animal. It returns an RGB PIL image at the original resolution, preserving pixels outside the expanded mask.

The model is downloaded automatically on first use and cached locally. It is loaded once and reused for subsequent images. On Apple Silicon, Core ML acceleration is used automatically.

Additional options include `num_inference_steps`, `guidance_scale`, and `mask_dilation`. Increasing the number of inference steps (e.g., to 20) allows more sampling at the cost of longer processing times.

!!! warning

    Inpainting can introduce artificial objects or textures, so generated backgrounds should be inspected before use. Unlike the constant-fill views used in standard [CFR and SSI evaluation](cfr.md), inpainted backgrounds contain generated visual information and should be treated as a separate experimental condition.
