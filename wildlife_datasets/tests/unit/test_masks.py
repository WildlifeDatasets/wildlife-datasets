import gzip
import json
import os
import tempfile
import unittest
from unittest import mock

import numpy as np
import pandas as pd
import pycocotools.mask as mask_coco
from PIL import Image

from wildlife_datasets.datasets import Melops, WildlifeDataset
from wildlife_datasets.datasets.core.masks import MaskReader

IMG_SIZE = (12, 8)  # (width, height)
BOX_A = [1, 1, 4, 4]  # x, y, w, h
BOX_B = [6, 2, 5, 5]


class Animals(WildlifeDataset):
    masks_url = "user/masks/data/Animals"


class AnimalsV2(Animals):
    pass


def make_record(
    annotation_id: str,
    path: str,
    bbox: list | None,
    known_crop: bool = True,
    accepted: bool = True,
    input_size: tuple[int, int] | None = None,
) -> dict:
    x, y, w, h = bbox if bbox is not None else (0, 0, *IMG_SIZE)
    if bbox is None:
        source_transform = "resize_full_dataset_image"
    elif known_crop:
        source_transform = "crop"
    else:
        source_transform = "source_bbox_crop_then_resize"
    return {
        "annotation_id": annotation_id,
        "source_image": path,
        "source_size_wh": list(IMG_SIZE) if known_crop else None,
        "source_crop_xyxy": [x, y, x + w, y + h] if known_crop and bbox is not None else None,
        "source_transform": source_transform,
        "input_size_wh": list(input_size or (w, h)),
        "accepted": accepted,
    }


def make_reader(root: str, records: list[dict], mask: np.ndarray | None = None) -> MaskReader:
    """Writes and loads a mask release. By default each mask covers its whole input."""

    annotations = []
    for record in records:
        segmentation = None
        if record["accepted"]:
            w, h = record["input_size_wh"]
            pixels = np.ones((h, w), dtype=np.uint8) if mask is None else mask
            segmentation = mask_coco.encode(np.asfortranarray(pixels))
            segmentation["counts"] = segmentation["counts"].decode("ascii")
        annotations.append(
            {
                "annotation_id": record["annotation_id"],
                "present": record["accepted"],
                "segmentation": segmentation,
            }
        )
    with gzip.open(os.path.join(root, "masks.json.gz"), "wt", encoding="utf-8") as file:
        json.dump({"format": "cfr-mask-rle-v1", "annotations": annotations}, file)
    pd.DataFrame(records).to_parquet(os.path.join(root, "metadata.parquet"))
    return MaskReader(root)


def box_mask(bbox: list) -> np.ndarray:
    mask = np.zeros((IMG_SIZE[1], IMG_SIZE[0]), dtype=bool)
    x, y, w, h = bbox
    mask[y : y + h, x : x + w] = True
    return mask


def box_polygon(bbox: list) -> list:
    x, y, w, h = bbox
    return [x, y, x + w, y, x + w, y + h, x, y + h]


class MasksTestCase(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.root = self._tmp.name
        for name in ("img0.png", "img1.png"):
            Image.new("RGB", IMG_SIZE, color=(255, 0, 0)).save(os.path.join(self.root, name))

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def make_df(self, **columns) -> pd.DataFrame:
        df = pd.DataFrame({"image_id": ["a", "b"], "identity": ["x", "y"], "path": ["img0.png", "img1.png"]})
        for name, values in columns.items():
            df[name] = values
        return df

    def build(self, df: pd.DataFrame, records: list[dict] | None, **kwargs) -> WildlifeDataset:
        reader = None if records is None else make_reader(self.root, records)
        with mock.patch.object(MaskReader, "from_hub", return_value=reader):
            return Animals(self.root, df=df, **kwargs)


class TestChoosingMasks(MasksTestCase):
    def test_generated_masks_are_used_by_default(self) -> None:
        records = [make_record("a", "img0.png", BOX_A), make_record("b", "img1.png", None)]
        dataset = self.build(self.make_df(), records)
        self.assertTrue(dataset.masks)
        np.testing.assert_array_equal(dataset[0].mask, box_mask(BOX_A))
        self.assertTrue(dataset[1].mask.all())

    def test_constructor_does_not_download(self) -> None:
        with mock.patch.object(MaskReader, "from_hub", return_value=None) as from_hub:
            dataset = Animals(self.root, df=self.make_df())
        self.assertFalse(dataset.masks)
        self.assertIsNone(dataset[0].mask)
        for call in from_hub.call_args_list:
            self.assertTrue(call.kwargs["local_files_only"])

    def test_original_masks_are_used_by_default(self) -> None:
        df = self.make_df(segmentation=[box_polygon(BOX_B), np.nan])
        dataset = self.build(df, None)
        self.assertTrue(dataset.masks)
        np.testing.assert_array_equal(dataset[0].mask, box_mask(BOX_B))
        self.assertIsNone(dataset[1].mask)

    def test_generated_masks_only_fill_missing_original_masks(self) -> None:
        df = self.make_df(segmentation=[box_polygon(BOX_B), np.nan])
        records = [make_record("a", "img0.png", BOX_A), make_record("b", "img1.png", BOX_A)]
        dataset = self.build(df, records)
        np.testing.assert_array_equal(dataset[0].mask, box_mask(BOX_B))
        np.testing.assert_array_equal(dataset[1].mask, box_mask(BOX_A))

    def test_original_masks_are_enough_without_generated_masks(self) -> None:
        df = self.make_df(segmentation=[box_polygon(BOX_B), np.nan])
        dataset = self.build(df, None)
        self.assertEqual([dataset.has_mask(i) for i in range(2)], [True, False])

    def test_mask_view_without_matching_mask_raises(self) -> None:
        with self.assertRaisesRegex(ValueError, "no masks found"):
            self.build(self.make_df(), [make_record("a", "other.png", BOX_A)], view="foreground_crop")

    def test_mask_view_without_downloaded_masks_raises(self) -> None:
        df = self.make_df(segmentation=[box_polygon(BOX_B), np.nan])
        with self.assertRaisesRegex(ValueError, "not downloaded"):
            self.build(df, None, view="foreground_crop")

    def test_rejected_mask_is_missing(self) -> None:
        records = [make_record("a", "img0.png", BOX_A), make_record("b", "img1.png", BOX_A, accepted=False)]
        dataset = self.build(self.make_df(), records)
        self.assertEqual([dataset.has_mask(i) for i in range(2)], [True, False])
        self.assertIsNone(dataset[1].mask)

    def test_subset_keeps_masks(self) -> None:
        records = [make_record("a", "img0.png", BOX_A), make_record("b", "img1.png", BOX_B)]
        dataset = self.build(self.make_df(), records)
        subset = dataset.get_subset([1])
        np.testing.assert_array_equal(subset[0].mask, box_mask(BOX_B))


class TestMelopsMasks(MasksTestCase):
    def setUp(self) -> None:
        super().setUp()
        pd.DataFrame(
            {"filename_year": ["img0"], "ID": [1], "date": ["01.01.2020"], "year": [2020], "blurry": [0]}
        ).to_csv(os.path.join(self.root, "Melops_metadata.txt"), sep="\t", index=False)
        # In the 12 x 8 body image the full head box is [-3, 2, 6, 4].
        boxes = {"filename_year": ["img0"]}
        for part, center, size in [("body", 0.5, 0.5), ("head", 0.25, 0.25), ("headless", 0.625, 0.25)]:
            boxes.update(zip(Melops._bbox_columns(part), [center, 0.5, size, size]))
        pd.DataFrame(boxes).to_csv(os.path.join(self.root, "Melops_bbox_coords.txt"), sep="\t", index=False)

    def test_head_mask_is_clipped_after_placement(self) -> None:
        record = make_record("melops_ann_1", "Melops_head/img0.jpg", None, input_size=(6, 4))
        record["source_size_wh"] = [6, 4]
        record["source_crop_xyxy"] = [0, 0, 6, 4]
        mask = np.zeros((4, 6), dtype=np.uint8)
        mask[:, 3:5] = 1
        reader = make_reader(self.root, [record], mask)
        with mock.patch.object(MaskReader, "from_hub", return_value=reader):
            dataset = Melops(self.root, bbox="head")
        self.assertTrue(dataset.has_mask(0))
        item = dataset[0]
        self.assertEqual(item.bbox, [0, 2, 3, 4])
        np.testing.assert_array_equal(item.mask, box_mask([0, 2, 2, 4]))
        np.testing.assert_array_equal(item.crop_bbox().mask, mask[:, 3:])

    def test_other_parts_do_not_load_head_masks(self) -> None:
        with mock.patch.object(MaskReader, "from_hub") as from_hub:
            for part in (None, "body", "headless"):
                dataset = Melops(self.root, bbox=part)
                self.assertFalse(dataset.has_mask(0))
                self.assertIsNone(dataset[0].mask)
            from_hub.assert_not_called()


class TestPlacingMasks(MasksTestCase):
    def check_two_animals(self, known_crop: bool) -> None:
        df = self.make_df(path=["img0.png", "img0.png"], bbox=[BOX_A, BOX_B])
        records = [
            make_record("b", "img0.png", BOX_B, known_crop=known_crop),
            make_record("a", "img0.png", BOX_A, known_crop=known_crop),
        ]
        dataset = self.build(df, records)
        np.testing.assert_array_equal(dataset[0].mask, box_mask(BOX_A))
        np.testing.assert_array_equal(dataset[1].mask, box_mask(BOX_B))

    def test_two_animals_matched_by_bbox(self) -> None:
        self.check_two_animals(known_crop=True)

    def test_two_animals_matched_by_image_id(self) -> None:
        self.check_two_animals(known_crop=False)

    def test_two_animals_without_bbox_and_matching_id_raise(self) -> None:
        df = self.make_df(path=["img0.png", "img0.png"])
        records = [make_record("c", "img0.png", BOX_A), make_record("d", "img0.png", BOX_B)]
        with self.assertRaisesRegex(ValueError, "Ambiguous"):
            self.build(df, records)

    def test_resized_mask_is_placed_into_bbox(self) -> None:
        df = self.make_df(bbox=[BOX_A, BOX_B])
        records = [make_record("a", "img0.png", BOX_A, known_crop=False, input_size=(8, 8))]
        dataset = self.build(df, records)
        np.testing.assert_array_equal(dataset[0].mask, box_mask(BOX_A))

    def test_wrong_source_size_without_a_crop_raises(self) -> None:
        record = make_record("a", "img0.png", None)
        record["source_size_wh"] = [6, 4]
        dataset = self.build(self.make_df(), [record])
        with self.assertRaisesRegex(ValueError, "Source image size"):
            dataset[0]

    def test_bbox_with_different_shape_raises(self) -> None:
        df = self.make_df(bbox=[BOX_A, BOX_B])
        records = [make_record("a", "img0.png", BOX_A, known_crop=False, input_size=(8, 4))]
        dataset = self.build(df, records)
        with self.assertRaisesRegex(ValueError, "shapes differ"):
            dataset[0]

    def test_unknown_position_raises(self) -> None:
        records = [make_record("a", "img0.png", BOX_A, known_crop=False)]
        dataset = self.build(self.make_df(), records)
        with self.assertRaisesRegex(ValueError, "No source crop geometry"):
            dataset[0]


class TestGetMasks(unittest.TestCase):
    def test_parent_masks_are_downloaded(self) -> None:
        with mock.patch.object(MaskReader, "from_hub") as from_hub:
            AnimalsV2.download_masks()
        from_hub.assert_called_once_with("user/masks/data/Animals")

    def test_unpublished_masks_raise(self) -> None:
        with (
            mock.patch.object(MaskReader, "from_hub") as from_hub,
            self.assertRaisesRegex(ValueError, "No generated masks are available for WildlifeDataset"),
        ):
            WildlifeDataset.download_masks()
        from_hub.assert_not_called()


if __name__ == "__main__":
    unittest.main()
