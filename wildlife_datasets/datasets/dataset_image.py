from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass, replace

import numpy as np
from PIL import Image

from . import utils

_CFR_FILL = (123, 116, 103)


@dataclass
class DatasetImage:
    """An indexed image with its aligned foreground mask, label, bounding box and CFR views.

    Methods such as `foreground` return a new item, so they can be chained.
    The color `fill` replaces the removed pixels. Images without a mask are returned unchanged.

    Attributes:
        image (Image.Image): RGB image.
        mask (np.ndarray | None): Boolean foreground mask, or None if unavailable.
        label (int | str | None): Identity label.
        bbox (list[float] | None): Bounding box [x, y, w, h] in image coordinates, or None if unavailable.
        idx (int | None): Positional index in the dataset.
    """

    image: Image.Image
    mask: np.ndarray | None
    label: int | str | None = None
    bbox: list[float] | None = None
    idx: int | None = None

    def _view(self, foreground: np.ndarray | Sequence[int], background: np.ndarray | Sequence[int]) -> DatasetImage:
        if self.mask is None:
            return self
        foreground = np.asarray(foreground, dtype=np.uint8)
        background = np.asarray(background, dtype=np.uint8)
        image = Image.fromarray(np.where(self.mask[..., None], foreground, background))
        return replace(self, image=image)

    def _crop(self, bbox: Sequence[float]) -> DatasetImage:
        width, height = self.image.size
        x, y, w, h = bbox
        x0 = max(int(round(x)), 0)
        y0 = max(int(round(y)), 0)
        x1 = min(int(round(x + w)), width)
        y1 = min(int(round(y + h)), height)
        image = self.image.crop((x0, y0, x1, y1))
        mask = None
        if self.mask is not None:
            mask = self.mask[y0:y1, x0:x1]
        return replace(self, image=image, mask=mask, bbox=[0, 0, x1 - x0, y1 - y0])

    def _has_animal(self) -> bool:
        return self.mask is not None and bool(self.mask.any())

    def _crop_to_mask(self) -> DatasetImage:
        ys, xs = np.nonzero(self.mask)
        x = int(xs.min())
        y = int(ys.min())
        w = int(xs.max()) - x + 1
        h = int(ys.max()) - y + 1
        return self._crop([x, y, w, h])

    def auto(self) -> DatasetImage:
        """Same as `foreground_crop` if the image has a mask and as `crop_bbox` otherwise."""
        if self._has_animal():
            return self.foreground_crop()
        return self.crop_bbox()

    def foreground(self, fill: Sequence[int] = _CFR_FILL) -> DatasetImage:
        """Animal with the background filled."""
        return self._view(np.asarray(self.image.convert("RGB")), fill)

    def background(self, fill: Sequence[int] = _CFR_FILL) -> DatasetImage:
        """Background with the animal filled."""
        return self._view(fill, np.asarray(self.image.convert("RGB")))

    def silhouette(self, fill: Sequence[int] = _CFR_FILL) -> DatasetImage:
        """Black animal silhouette with the background filled."""
        return self._view((0, 0, 0), fill)

    def foreground_crop(self, fill: Sequence[int] = _CFR_FILL) -> DatasetImage:
        """Same as `foreground` but cropped to the mask."""
        if not self._has_animal():
            return self
        return self.foreground(fill)._crop_to_mask()

    def background_crop(self, fill: Sequence[int] = _CFR_FILL) -> DatasetImage:
        """Same as `background` but cropped to the mask."""
        if not self._has_animal():
            return self
        return self.background(fill)._crop_to_mask()

    def crop_bbox(self) -> DatasetImage:
        """Image cropped to its bounding box or the unchanged image if it has none."""
        if self.bbox is None:
            return self
        return self._crop(self.bbox)

    def crop_black(self) -> DatasetImage:
        """Image without its black border."""
        return replace(self, image=utils.crop_black(self.image), mask=None, bbox=None)

    def crop_white(self) -> DatasetImage:
        """Image without its white border."""
        return replace(self, image=utils.crop_white(self.image), mask=None, bbox=None)

    @property
    def cfr_views(self) -> dict[str, Image.Image]:
        """Return full, foreground, shortcut, and silhouette views as RGB images.

        All views share the source image's coordinates. Apply the same model
        preprocessing to each view afterwards. A missing mask raises ValueError,
        because the views would equal the full image and distort the CFR and SSI metrics.
        """
        if self.mask is None:
            raise ValueError(f"Image {self.idx} has no mask. Use has_mask() to select images with masks.")
        return {
            "full": self.image.copy(),
            "foreground": self.foreground().image,
            "shortcut": self.background().image,
            "silhouette": self.silhouette().image,
        }


VIEWS = {
    "auto": DatasetImage.auto,
    "bbox": DatasetImage.crop_bbox,
    "crop_black": DatasetImage.crop_black,
    "crop_white": DatasetImage.crop_white,
    "foreground": DatasetImage.foreground,
    "background": DatasetImage.background,
    "silhouette": DatasetImage.silhouette,
    "foreground_crop": DatasetImage.foreground_crop,
    "background_crop": DatasetImage.background_crop,
}

MASK_VIEWS = ["foreground", "background", "silhouette", "foreground_crop", "background_crop"]


class ItemView:
    """Marks a function which changes the whole `DatasetImage` and not only its image."""

    def __init__(self, function: Callable[[DatasetImage], DatasetImage]) -> None:
        self.function = function

    def __call__(self, item: DatasetImage) -> DatasetImage:
        return self.function(item)


def apply_view(item: DatasetImage, view: str | Callable | list[str | Callable] | None) -> DatasetImage:
    if view is None:
        return item
    if isinstance(view, list):
        for v in view:
            item = apply_view(item, v)
        return item
    if isinstance(view, str):
        function = VIEWS[view]
        return function(item)
    if isinstance(view, ItemView):
        return view(item)
    image = view(item.image)
    if not isinstance(image, Image.Image):
        raise TypeError(f"A view must return a PIL image, got {type(image).__name__}.")
    return replace(item, image=image)
