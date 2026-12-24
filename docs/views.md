# Images and views

Many datasets contain uncropped images with bounding boxes or segmentation masks. Views use these annotations to crop the image or to remove its background, so that the model sees mainly the animal.

## Selecting a view

A view is selected by the `view` argument when the dataset is created:

```python
from wildlife_datasets import datasets

dataset = datasets.SeaTurtleID2022("data/SeaTurtleID2022", view="bbox")
dataset[0].image
```

The view is applied to every loaded item. It can also be changed later by `dataset.view = "bbox"`. Without a view, the original image is returned.

## Available views

| View | Description | Needs |
|---|---|---|
| `"bbox"` | Crops the image to its bounding box. | bounding boxes |
| `"crop_black"` | Removes black borders around the image. | nothing |
| `"crop_white"` | Removes white borders around the image. | nothing |
| `"foreground"` | Keeps the animal and replaces the background by a constant color. | masks |
| `"background"` | Keeps the background and replaces the animal by a constant color. | masks |
| `"silhouette"` | Shows the animal as a black silhouette. | masks |
| `"foreground_crop"` | Same as `"foreground"`, cropped to the animal. | masks |
| `"background_crop"` | Same as `"background"`, cropped to the animal. | masks |
| `"auto"` | Same as `"foreground_crop"` if the image has a mask, otherwise same as `"bbox"`. | nothing |

The views which need bounding boxes or masks raise an error when the dataset has none. Images without a bounding box or a mask are returned unchanged. The replaced regions use the ImageNet mean color `(123, 116, 103)`.

The following figure shows all views of one image of SeaTurtleID2022, whose bounding boxes and masks cover the head:

![](images/views.png)

The [metadata table](metadata.md) shows which datasets have bounding boxes and masks. Generated masks must be downloaded before mask views can be used, see [segmentation masks](masks.md).

## Combining views

A list of views applies them in order. The bounding box and the mask stay aligned with the image after each step. The following example first crops the image to the bounding box and then removes the background:

```python
dataset = datasets.SeaTurtleID2022("data/SeaTurtleID2022", view=["bbox", "foreground"])
```

## Views of a single item

The same operations are available as methods of the item. They return a new item, so they can be chained and accept a custom `fill` color:

```python
item = dataset.load_item(0)
item.crop_bbox().foreground(fill=(255, 255, 255)).image
```

`dataset.load_item(idx)` returns the item without the dataset view, while `dataset[idx]` applies it.

## Other transformations

Views only crop or mask the image. Other transformations, such as resizing, normalization or augmentations, are not part of the dataset. They are applied to the loaded image, for example

```python
dataset[0].image.resize((224, 224))
```

or by [WildlifeTools](https://github.com/WildlifeDatasets/wildlife-tools) when training a model. When transforming the image and its mask together, apply the same spatial transformation to both, as shown in [segmentation masks](masks.md#using-masks-for-image-augmentation).

## Plotting

`dataset.plot_grid()` plots a grid of random images with the dataset view applied. Use `keep_view=False` to plot the original images. Specific images are plotted by their positions:

```python
dataset.plot_grid(idx=[0, 1, 2, 3], n_rows=1, n_cols=4)
```
