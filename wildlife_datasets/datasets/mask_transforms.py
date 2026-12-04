from __future__ import annotations

import random
from collections.abc import Callable, Sequence
from typing import TYPE_CHECKING

import numpy as np
from PIL import Image

from . import utils

if TYPE_CHECKING:
    from .datasets import DatasetImage

MaskTransform = Callable[["DatasetImage"], Image.Image | dict[str, Image.Image]]

CFR_FILL = (123, 116, 103)


def mask_bbox(mask: np.ndarray | None) -> list[int] | None:
    """Bounding box [x, y, w, h] of the mask extent, or None if the mask is missing or empty."""
    if mask is None or not mask.any():
        return None
    ys, xs = np.nonzero(mask)
    return [int(xs.min()), int(ys.min()), int(xs.max() - xs.min() + 1), int(ys.max() - ys.min() + 1)]


class Full:
    """Return the image unchanged."""

    def __call__(self, item: DatasetImage) -> Image.Image:
        return item.image


class BboxCrop:
    """Crop the image to `item.bbox`; return it unchanged if the bbox is missing."""

    def __call__(self, item: DatasetImage) -> Image.Image:
        if item.bbox is None:
            return item.image
        x, y, w, h = item.bbox
        return item.image.crop((x, y, x + w, y + h))


class Mask:
    """Fill the background (or the object if `invert`) by `fill`, optionally crop to the mask extent.

    Return the image unchanged if the mask is missing, or if it is empty and `crop` is set.
    """

    def __init__(self, invert: bool = False, crop: bool = False, fill: tuple[int, int, int] = (0, 0, 0)) -> None:
        self.invert = invert
        self.crop = crop
        self.fill = np.array(fill, dtype=np.uint8)

    def __call__(self, item: DatasetImage) -> Image.Image:
        bbox = mask_bbox(item.mask)
        if item.mask is None or (self.crop and bbox is None):
            return item.image
        mask = item.mask
        if self.invert:
            mask = ~mask
        img = np.asarray(item.image.convert("RGB"))
        output = Image.fromarray(np.where(mask[..., np.newaxis], img, self.fill))
        if self.crop:
            x, y, w, h = bbox
            output = output.crop((x, y, x + w, y + h))
        return output


class CropBlack:
    """Crop black borders around the image."""

    def __call__(self, item: DatasetImage) -> Image.Image:
        return utils.crop_black(item.image)


class CropWhite:
    """Crop white borders around the image."""

    def __call__(self, item: DatasetImage) -> Image.Image:
        return utils.crop_white(item.image)


class View:
    """Return one view of the item: image, foreground, background, shortcut or silhouette."""

    def __init__(self, name: str) -> None:
        self.name = name

    def __call__(self, item: DatasetImage) -> Image.Image:
        return getattr(item, self.name)


class Views:
    """Return a dict of transforms applied to the item, e.g. several views at once."""

    def __init__(self, transforms: dict[str, MaskTransform]) -> None:
        self.transforms = transforms

    def __call__(self, item: DatasetImage) -> dict[str, Image.Image]:
        return {name: transform(item) for name, transform in self.transforms.items()}


class RandomChoice:
    """Apply one randomly chosen transform, e.g. a random view for training."""

    def __init__(self, transforms: Sequence[MaskTransform], weights: Sequence[float] | None = None) -> None:
        self.transforms = list(transforms)
        self.weights = weights

    def __call__(self, item: DatasetImage) -> Image.Image | dict[str, Image.Image]:
        transform = random.choices(self.transforms, weights=self.weights)[0]
        return transform(item)


CFR_VIEWS = Views(
    {
        "full": View("image"),
        "foreground": View("foreground"),
        "shortcut": View("shortcut"),
        "silhouette": View("silhouette"),
    }
)

IMG_LOAD = {
    "full": Full(),
    "bbox": BboxCrop(),
    "full_mask": Mask(),
    "full_hide": Mask(invert=True),
    "bbox_mask": Mask(crop=True),
    "bbox_hide": Mask(invert=True, crop=True),
    "crop_black": CropBlack(),
    "crop_white": CropWhite(),
}
