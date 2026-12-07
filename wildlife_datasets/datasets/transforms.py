from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Callable, Sequence
from dataclasses import replace
from typing import TYPE_CHECKING, Any

import numpy as np
from PIL import Image

from . import utils

if TYPE_CHECKING:
    from .datasets import DatasetImage


def mask_bbox(mask: np.ndarray | None) -> list[int] | None:
    if mask is None or not mask.any():
        return None
    ys, xs = np.nonzero(mask)
    x = int(xs.min())
    y = int(ys.min())
    w = int(xs.max()) - x + 1
    h = int(ys.max()) - y + 1
    return [x, y, w, h]


def crop_item(item: DatasetImage, bbox: Sequence[float]) -> DatasetImage:
    width, height = item.image.size
    x, y, w, h = bbox
    x0 = max(int(round(x)), 0)
    y0 = max(int(round(y)), 0)
    x1 = min(int(round(x + w)), width)
    y1 = min(int(round(y + h)), height)
    image = item.image.crop((x0, y0, x1, y1))
    mask = None
    if item.mask is not None:
        mask = item.mask[y0:y1, x0:x1]
    return replace(item, image=image, mask=mask, bbox=[0, 0, x1 - x0, y1 - y0])


class ItemTransform(ABC):
    @abstractmethod
    def __call__(self, item: DatasetImage) -> DatasetImage:
        pass


class Full(ItemTransform):
    def __call__(self, item: DatasetImage) -> DatasetImage:
        return item


class BboxCrop(ItemTransform):
    def __call__(self, item: DatasetImage) -> DatasetImage:
        if item.bbox is None:
            return item
        return crop_item(item, item.bbox)


class Mask(ItemTransform):
    def __init__(self, invert: bool = False, crop: bool = False, fill: Sequence[int] = (0, 0, 0)) -> None:
        self.invert = invert
        self.crop = crop
        self.fill = np.array(fill, dtype=np.uint8)

    def __call__(self, item: DatasetImage) -> DatasetImage:
        if item.mask is None:
            return item
        bbox = mask_bbox(item.mask)
        if self.crop and bbox is None:
            return item
        img = np.asarray(item.image.convert("RGB"))
        if self.invert:
            image = item._view(self.fill, img)
        else:
            image = item._view(img, self.fill)
        item = replace(item, image=image)
        if self.crop:
            item = crop_item(item, bbox)
        return item


class CropBlack(ItemTransform):
    def __call__(self, item: DatasetImage) -> DatasetImage:
        return replace(item, image=utils.crop_black(item.image), mask=None, bbox=None)


class CropWhite(ItemTransform):
    def __call__(self, item: DatasetImage) -> DatasetImage:
        return replace(item, image=utils.crop_white(item.image), mask=None, bbox=None)


class ImageOnly(ItemTransform):
    def __init__(self, transform: Callable[[Image.Image], Any]) -> None:
        self.transform = transform

    def __call__(self, item: DatasetImage) -> DatasetImage:
        return replace(item, image=self.transform(item.image))


class Compose(ItemTransform):
    def __init__(self, transforms: Sequence[ItemTransform]) -> None:
        self.transforms = list(transforms)

    def __call__(self, item: DatasetImage) -> DatasetImage:
        for transform in self.transforms:
            item = transform(item)
        return item


IMG_LOAD_TRANSFORMS = {
    "full": Full(),
    "bbox": BboxCrop(),
    "full_mask": Mask(),
    "full_hide": Mask(invert=True),
    "bbox_mask": Mask(crop=True),
    "bbox_hide": Mask(invert=True, crop=True),
    "crop_black": CropBlack(),
    "crop_white": CropWhite(),
}
