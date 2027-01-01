import os
import tempfile
import unittest

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pycocotools.mask as mask_coco
from PIL import Image

from wildlife_datasets.datasets import utils as ds_utils

from .utils import create_dataset

# A small, fully-known image: red (255, 0, 0) everywhere except a blue
# (0, 0, 255) rectangle at BOX = (x, y, w, h). Every test below can therefore
# assert exact pixel values, not just output sizes.
IMG_SIZE = (8, 8)  # (width, height)
BOX = (2, 2, 4, 4)  # x, y, w, h
RED = (255, 0, 0)
BLUE = (0, 0, 255)
BLACK = (0, 0, 0)
GREY = (123, 116, 103)


def make_box_mask() -> np.ndarray:
    """Boolean mask matching BOX. Shape is (height, width), matching image array order."""
    w_img, h_img = IMG_SIZE
    mask = np.zeros((h_img, w_img), dtype=bool)
    x, y, w, h = BOX
    mask[y : y + h, x : x + w] = True
    return mask


def make_polygon() -> list:
    """BOX as a COCO-style polygon: [x0, y0, x1, y1, x2, y2, x3, y3]."""
    x, y, w, h = BOX
    return [x, y, x + w, y, x + w, y + h, x, y + h]


def mask_to_uncompressed_rle_counts(mask: np.ndarray) -> list:
    """Encodes a boolean mask as COCO uncompressed-RLE `counts` (column-major run-lengths).

    Written from scratch (not derived via pycocotools) so it exercises the
    "list counts" branch of `_prepare_segmentation` independently of whatever
    `mask_coco.encode` happens to produce.
    """

    flat = mask.flatten(order="F")
    counts = []
    current = False
    run_length = 0
    for val in flat:
        if bool(val) == current:
            run_length += 1
        else:
            counts.append(run_length)
            current = bool(val)
            run_length = 1
    counts.append(run_length)
    return counts


def make_test_image() -> Image.Image:
    img = Image.new("RGB", IMG_SIZE, color=RED)
    x, y, w, h = BOX
    for i in range(x, x + w):
        for j in range(y, y + h):
            img.putpixel((i, j), BLUE)
    return img


def make_dataframe(root, image_name="img.png", bbox=None, segmentation=None):
    make_test_image().save(os.path.join(root, image_name))
    row = {"image_id": 0, "identity": "id0", "path": image_name}
    if bbox is not None:
        row["bbox"] = bbox
    if segmentation is not None:
        row["segmentation"] = segmentation
    return pd.DataFrame([row])


class ImageLoadingTestCase(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.root = self._tmp.name

    def tearDown(self):
        self._tmp.cleanup()

    def build(self, bbox=None, segmentation=None, **kwargs):
        df = make_dataframe(self.root, bbox=bbox, segmentation=segmentation)
        return create_dataset(df, root=self.root, check_files=True, **kwargs)


class TestViews(ImageLoadingTestCase):
    def test_no_view_returns_image_unchanged(self) -> None:
        dataset = self.build(bbox=list(BOX), segmentation=make_polygon())
        img = dataset[0].image
        self.assertEqual(img.size, IMG_SIZE)
        self.assertEqual(img.getpixel((0, 0)), RED)
        self.assertEqual(img.getpixel((3, 3)), BLUE)

    def test_bbox_crops_to_box(self):
        dataset = self.build(bbox=list(BOX), view="bbox")
        img = dataset[0].image
        self.assertEqual(img.size, (BOX[2], BOX[3]))
        self.assertTrue(np.all(np.asarray(img) == BLUE))

    def test_foreground_fills_background_keeps_object(self) -> None:
        dataset = self.build(segmentation=make_polygon(), view="foreground")
        img = dataset[0].image
        self.assertEqual(img.size, IMG_SIZE)
        self.assertEqual(img.getpixel((0, 0)), GREY)
        self.assertEqual(img.getpixel((3, 3)), BLUE)

    def test_background_fills_object_keeps_background(self) -> None:
        dataset = self.build(segmentation=make_polygon(), view="background")
        img = dataset[0].image
        self.assertEqual(img.size, IMG_SIZE)
        self.assertEqual(img.getpixel((0, 0)), RED)
        self.assertEqual(img.getpixel((3, 3)), GREY)

    def test_foreground_crop_crops_to_object_bbox_and_keeps_it(self) -> None:
        dataset = self.build(segmentation=make_polygon(), view="foreground_crop")
        img = dataset[0].image
        self.assertEqual(img.size, (BOX[2], BOX[3]))
        self.assertTrue(np.all(np.asarray(img) == BLUE))

    def test_background_crop_of_object_filling_its_own_bbox_is_all_fill(self) -> None:
        dataset = self.build(segmentation=make_polygon(), view="background_crop")
        img = dataset[0].image
        self.assertEqual(img.size, (BOX[2], BOX[3]))
        self.assertTrue(np.all(np.asarray(img) == GREY))

    def test_auto_picks_foreground_crop_when_segmentation_present(self) -> None:
        dataset = self.build(bbox=[0, 0, *IMG_SIZE], segmentation=make_polygon(), view="auto")
        self.assertEqual(dataset[0].image.size, (BOX[2], BOX[3]))

    def test_auto_picks_bbox_when_only_bbox_present(self):
        dataset = self.build(bbox=list(BOX), view="auto")
        self.assertEqual(dataset[0].image.size, (BOX[2], BOX[3]))

    def test_auto_returns_image_unchanged_when_neither_present(self) -> None:
        dataset = self.build(view="auto")
        self.assertEqual(dataset[0].image.size, IMG_SIZE)

    def test_crop_black_keeps_mask_and_bbox_aligned(self) -> None:
        # Black border around a red area (x 2-7, y 1-6) with a blue animal (x 4-5, y 3-4).
        array = np.zeros((8, 10, 3), dtype=np.uint8)
        array[1:7, 2:8] = RED
        array[3:5, 4:6] = BLUE
        Image.fromarray(array).save(os.path.join(self.root, "img.png"))
        df = pd.DataFrame(
            [
                {
                    "image_id": 0,
                    "identity": "id0",
                    "path": "img.png",
                    "bbox": [4, 3, 2, 2],
                    "segmentation": [4, 3, 6, 3, 6, 5, 4, 5],
                }
            ]
        )
        dataset = create_dataset(df, root=self.root, view=["crop_black", "foreground"])
        item = dataset[0]
        expected_mask = np.zeros((6, 6), dtype=bool)
        expected_mask[2:4, 2:4] = True
        self.assertEqual(item.image.size, (6, 6))
        np.testing.assert_array_equal(item.mask, expected_mask)
        self.assertEqual(item.bbox, [2, 2, 2, 2])
        pixels = np.asarray(item.image)
        self.assertTrue(np.all(pixels[expected_mask] == BLUE))
        self.assertTrue(np.all(pixels[~expected_mask] == GREY))

    def test_invalid_view_raises(self) -> None:
        with self.assertRaises(ValueError):
            self.build(view="not_a_real_mode")

    def test_bbox_mode_without_bbox_column_raises(self):
        with self.assertRaises(ValueError):
            self.build(view="bbox")

    def test_foreground_crop_mode_without_segmentation_column_raises(self) -> None:
        with self.assertRaises(ValueError):
            self.build(bbox=list(BOX), view="foreground_crop")


class TestSegmentationFormats(ImageLoadingTestCase):
    def test_polygon_list(self):
        dataset = self.build(segmentation=make_polygon(), view="foreground_crop")
        img = dataset[0].image
        self.assertEqual(img.size, (BOX[2], BOX[3]))
        self.assertTrue(np.all(np.asarray(img) == BLUE))

    def test_uncompressed_rle_list_counts(self):
        mask = make_box_mask()
        rle = {"counts": mask_to_uncompressed_rle_counts(mask), "size": [IMG_SIZE[1], IMG_SIZE[0]]}
        dataset = self.build(segmentation=rle, view="foreground_crop")
        img = dataset[0].image
        self.assertEqual(img.size, (BOX[2], BOX[3]))
        self.assertTrue(np.all(np.asarray(img) == BLUE))

    def test_compressed_rle_string_counts(self):
        mask = make_box_mask()
        fortran_mask = np.asfortranarray(mask.astype(np.uint8))
        rle = mask_coco.encode(fortran_mask)
        if isinstance(rle["counts"], bytes):
            rle["counts"] = rle["counts"].decode("ascii")
        dataset = self.build(segmentation=rle, view="foreground_crop")
        img = dataset[0].image
        self.assertEqual(img.size, (BOX[2], BOX[3]))
        self.assertTrue(np.all(np.asarray(img) == BLUE))

    def test_segmentation_as_path_to_mask_image(self):
        mask = make_box_mask().astype(np.uint8)
        mask_path = "mask.png"
        Image.fromarray(mask, mode="L").save(os.path.join(self.root, mask_path))
        dataset = self.build(segmentation=mask_path, view="foreground_crop")
        img = dataset[0].image
        self.assertEqual(img.size, (BOX[2], BOX[3]))
        self.assertTrue(np.all(np.asarray(img) == BLUE))

    def test_null_segmentation_is_passthrough(self):
        df_mask = make_dataframe(self.root, segmentation=make_polygon())
        df_null = make_dataframe(self.root, segmentation=np.nan)
        df = pd.concat([df_mask, df_null], ignore_index=True)
        df["image_id"] = [0, 1]
        dataset = create_dataset(df, root=self.root, view="foreground")
        img = dataset[1].image
        self.assertEqual(img.size, IMG_SIZE)
        self.assertEqual(img.getpixel((0, 0)), RED)
        self.assertEqual(img.getpixel((3, 3)), BLUE)

    def test_unrecognized_segmentation_type_raises(self):
        dataset = self.build(segmentation=12345, view="foreground")
        with self.assertRaises(ValueError):
            dataset[0]


class TestCropBlackWhite(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.root = self._tmp.name

    def tearDown(self):
        self._tmp.cleanup()

    def _make_bordered_image(self, border_color, content_color):
        size = (10, 10)  # width, height
        content_box = (3, 2, 6, 4)  # x0, y0, x1, y1 (exclusive), 3 wide x 2 tall
        img = Image.new("RGB", size, color=border_color)
        for x in range(content_box[0], content_box[2]):
            for y in range(content_box[1], content_box[3]):
                img.putpixel((x, y), content_color)
        return img, content_box

    def test_crop_black_trims_to_exact_content_box(self):
        img, content_box = self._make_bordered_image(BLACK, (255, 255, 255))
        cropped = ds_utils.crop_black(img)
        expected_size = (content_box[2] - content_box[0], content_box[3] - content_box[1])
        self.assertEqual(cropped.size, expected_size)

    def test_crop_white_trims_to_exact_content_box(self):
        img, content_box = self._make_bordered_image((255, 255, 255), BLACK)
        cropped = ds_utils.crop_white(img)
        expected_size = (content_box[2] - content_box[0], content_box[3] - content_box[1])
        self.assertEqual(cropped.size, expected_size)

    def test_crop_black_on_blank_image_returns_unchanged(self):
        img = Image.new("RGB", (8, 8), color=BLACK)
        cropped = ds_utils.crop_black(img)
        self.assertEqual(cropped.size, img.size)
        self.assertTrue(np.all(np.asarray(cropped) == np.asarray(img)))

    def test_crop_white_on_blank_image_returns_unchanged(self):
        img = Image.new("RGB", (8, 8), color=(255, 255, 255))
        cropped = ds_utils.crop_white(img)
        self.assertEqual(cropped.size, img.size)
        self.assertTrue(np.all(np.asarray(cropped) == np.asarray(img)))

    def test_crop_black_on_fully_white_image_returns_unchanged(self):
        img = Image.new("RGB", (8, 8), color=(255, 255, 255))
        cropped = ds_utils.crop_black(img)
        self.assertEqual(cropped.size, img.size)

    def test_crop_white_on_fully_black_image_returns_unchanged(self):
        img = Image.new("RGB", (8, 8), color=BLACK)
        cropped = ds_utils.crop_white(img)
        self.assertEqual(cropped.size, img.size)


class TestPlotGrid(ImageLoadingTestCase):
    def test_plots_viewed_images(self) -> None:
        dataset = self.build(bbox=list(BOX), view="bbox")
        fig = dataset.plot_grid(n_rows=1, n_cols=2, offset=10, img_min=20, idx=[0, 0])
        self.addCleanup(plt.close, fig)
        grid = np.asarray(fig.axes[0].images[0].get_array())
        self.assertEqual(grid.shape, (20, 50, 3))
        self.assertTrue(np.all(grid[:, :20] == BLUE))
        self.assertTrue(np.all(grid[:, 20:30] == BLACK))
        self.assertTrue(np.all(grid[:, 30:] == BLUE))


if __name__ == "__main__":
    unittest.main()
