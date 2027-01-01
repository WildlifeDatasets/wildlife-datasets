from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, replace

import numpy as np
from PIL import Image, ImageOps

from .utils import xywh_to_xyxy, xyxy_to_xywh

DEFAULT_FILL = (123, 116, 103)


@dataclass
class DatasetImage:
    """An indexed image with its aligned foreground mask, label, bounding box and CFR views.

    Views only crop or mask the image in its pixel space and keep `mask` and `bbox` aligned.
    They are not model transforms; resizing, augmentation and tensor conversion belong to WildlifeTools.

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
        x_start, y_start, x_end, y_end = xywh_to_xyxy(bbox)
        x0 = max(int(round(x_start)), 0)
        y0 = max(int(round(y_start)), 0)
        x1 = min(int(round(x_end)), width)
        y1 = min(int(round(y_end)), height)
        # Boxes without any pixels are handled as missing boxes
        if x1 <= x0 or y1 <= y0:
            return self
        image = self.image.crop((x0, y0, x1, y1))
        mask = None
        if self.mask is not None:
            mask = self.mask[y0:y1, x0:x1]
        bbox = self._shifted_bbox(x0, y0, x1 - x0, y1 - y0)
        return replace(self, image=image, mask=mask, bbox=bbox)

    def _shifted_bbox(self, x0: int, y0: int, width: int, height: int) -> list[float] | None:
        if self.bbox is None:
            return None
        x_start, y_start, x_end, y_end = xywh_to_xyxy(self.bbox)
        left = max(x_start - x0, 0)
        top = max(y_start - y0, 0)
        right = min(x_end - x0, width)
        bottom = min(y_end - y0, height)
        if right <= left or bottom <= top:
            return None
        return xyxy_to_xywh([left, top, right, bottom])

    def _crop_to_content(self, content: np.ndarray) -> DatasetImage:
        rows = content.any(axis=tuple(range(1, content.ndim)))
        cols = content.any(axis=0)
        if cols.ndim == 2:
            cols = cols.any(axis=1)
        ys = np.flatnonzero(rows)
        xs = np.flatnonzero(cols)
        if xs.size == 0:
            return self
        x = int(xs[0])
        y = int(ys[0])
        w = int(xs[-1]) - x + 1
        h = int(ys[-1]) - y + 1
        return self._crop([x, y, w, h])

    def _has_animal(self) -> bool:
        return self.mask is not None and bool(self.mask.any())

    def _crop_to_mask(self) -> DatasetImage:
        return self._crop_to_content(self.mask)

    def auto(self, fill: Sequence[int] = DEFAULT_FILL) -> DatasetImage:
        """Same as `foreground_crop` if the image has a mask and as `crop_bbox` otherwise."""
        if self._has_animal():
            return self.foreground_crop(fill)
        return self.crop_bbox()

    def foreground(self, fill: Sequence[int] = DEFAULT_FILL) -> DatasetImage:
        """Animal with the background filled."""
        return self._view(np.asarray(self.image.convert("RGB")), fill)

    def background(self, fill: Sequence[int] = DEFAULT_FILL) -> DatasetImage:
        """Background with the animal filled."""
        return self._view(fill, np.asarray(self.image.convert("RGB")))

    def silhouette(self, fill: Sequence[int] = DEFAULT_FILL) -> DatasetImage:
        """Black animal silhouette with the background filled."""
        return self._view((0, 0, 0), fill)

    def foreground_crop(self, fill: Sequence[int] = DEFAULT_FILL) -> DatasetImage:
        """Same as `foreground` but cropped to the mask."""
        if not self._has_animal():
            return self
        return self.foreground(fill)._crop_to_mask()

    def background_crop(self, fill: Sequence[int] = DEFAULT_FILL) -> DatasetImage:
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
        content = np.asarray(self.image.convert("RGB"))
        return self._crop_to_content(content)

    def crop_white(self) -> DatasetImage:
        """Image without its white border."""
        content = np.asarray(ImageOps.invert(self.image.convert("RGB")))
        return self._crop_to_content(content)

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

FILL_VIEWS = ["auto", *MASK_VIEWS]


def apply_view(
    item: DatasetImage,
    view: str | list[str] | None,
    fill: Sequence[int] = DEFAULT_FILL,
) -> DatasetImage:
    if view is None:
        return item
    if isinstance(view, list):
        for v in view:
            item = apply_view(item, v, fill)
        return item
    function = VIEWS[view]
    if view in FILL_VIEWS:
        return function(item, fill)
    return function(item)
