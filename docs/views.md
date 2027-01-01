# Images and views

Many datasets contain uncropped images with bounding boxes or segmentation masks. Views use these annotations to crop the image or to remove its background, so that the model sees mainly the animal. The following figure shows all views of one image of SeaTurtleID2022, whose bounding boxes and masks cover the head:

![](images/views.png)

## Selecting a view

A view is selected by the `view` argument when the dataset is created:

```python
from wildlife_datasets import datasets

dataset = datasets.SeaTurtleID2022("data/SeaTurtleID2022", view="bbox")
dataset[0].image
```

The view is applied to every loaded item. Without a view, the original image is returned. `dataset.load_item(idx)` returns the item without the dataset view, while `dataset[idx]` applies it.

The figure above shows the views which use bounding boxes and masks. Besides them, `"crop_black"` and `"crop_white"` remove black or white borders around the image.

??? note "All views"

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
    | `"auto"` | Same as `"foreground_crop"` if the image has a mask, otherwise same as `"bbox"`. If the image has neither, it is returned unchanged. | nothing |

The views which need bounding boxes or masks raise an error when the dataset has none. Images without a bounding box or a mask are returned unchanged. The replaced regions use a neutral color corresponding to the ImageNet RGB mean `(123, 116, 103)`.

The [metadata table](available_metadata.md) shows which datasets have bounding boxes and masks. Generated masks must be downloaded before mask views can be used, see [segmentation masks](masks.md).

## Combining views

A list of views applies them in order. The bounding box and the mask stay aligned with the image after each step. The following example first crops the image to the bounding box and then removes the background:

```python
dataset = datasets.SeaTurtleID2022("data/SeaTurtleID2022", view=["bbox", "foreground"])
```

## Views of a single item

The same operations are available as methods of the item: `crop_bbox()`, `foreground()`, `background()`, `silhouette()`, `foreground_crop()` and `background_crop()`. They return a new item with the transformed image and mask, so they can be chained and accept a custom `fill` color, for example `item.foreground(fill=(0, 0, 0))`:

```python
item = dataset.load_item(0)
item.crop_bbox().foreground(fill=(255, 255, 255)).image
```

## Other transformations

Views passed to the dataset are limited to the built-in names and only crop or mask the image. Other transformations, such as resizing, normalization or augmentations, are not part of the dataset. They are applied to the loaded item, for example

```python
dataset[0].image.resize((224, 224))
```

or by [WildlifeTools](https://github.com/WildlifeDatasets/wildlife-tools) when training a model.
