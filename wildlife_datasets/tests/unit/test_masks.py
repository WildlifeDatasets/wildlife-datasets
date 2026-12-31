import gzip
import json
import os
import tempfile
import unittest
from unittest import mock

import numpy as np
import pandas as pd
import pycocotools.mask as mask_coco
from huggingface_hub import constants, file_download
from huggingface_hub.file_download import repo_folder_name
from PIL import Image

from wildlife_datasets.datasets import WildlifeDataset, download_all_masks
from wildlife_datasets.datasets.core.masks import MaskReader

IMG_SIZE = (12, 8)  # (width, height)
BOX_A = [1, 1, 4, 4]  # x, y, w, h
BOX_B = [6, 2, 5, 5]


MASKS_URL = "user/masks/data/Animals"
OTHERS_MASKS_URL = "user/masks/data/Others"
COMMIT_1 = "1" * 40
COMMIT_2 = "2" * 40


class Animals(WildlifeDataset):
    masks_url = None


class AnimalsV2(Animals):
    pass


class Others(WildlifeDataset):
    masks_url = None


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


def make_reader(root: str, records: list[dict]) -> MaskReader:
    """Writes a mask release, where each mask covers its whole input, and loads it."""

    annotations = []
    for record in records:
        segmentation = None
        if record["accepted"]:
            w, h = record["input_size_wh"]
            segmentation = mask_coco.encode(np.ones((h, w), dtype=np.uint8, order="F"))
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
        patcher = mock.patch.object(Animals, "masks_url", MASKS_URL)
        patcher.start()
        self.addCleanup(patcher.stop)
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
        with mock.patch.object(MaskReader, "from_cache", return_value=reader):
            return Animals(self.root, df=df, **kwargs)


class TestChoosingMasks(MasksTestCase):
    def test_generated_masks_are_used_by_default(self) -> None:
        records = [make_record("a", "img0.png", BOX_A), make_record("b", "img1.png", None)]
        dataset = self.build(self.make_df(), records)
        self.assertTrue(dataset.masks)
        np.testing.assert_array_equal(dataset[0].mask, box_mask(BOX_A))
        self.assertTrue(dataset[1].mask.all())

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


class FakeHub:
    """Replaces `snapshot_download` by writing the masks of each commit into a local Hugging Face cache."""

    def __init__(self, cache: str) -> None:
        self.cache = cache
        self.commits = [COMMIT_1]
        self.missing = set()

    def snapshot_download(
        self,
        repo_id: str,
        repo_type: str,
        revision: str = "main",
        allow_patterns: str | None = None,
    ) -> str:
        commit = self.commits[-1] if revision == "main" else revision
        repo_folder = repo_folder_name(repo_id=repo_id, repo_type=repo_type)
        snapshot_path = os.path.join(self.cache, repo_folder, "snapshots", commit)
        folder = allow_patterns.removesuffix("/*")
        if (commit, folder) not in self.missing:
            path = os.path.join(snapshot_path, folder)
            os.makedirs(path, exist_ok=True)
            make_reader(path, [make_record(commit, "img0.png", BOX_A)])
        return snapshot_path


class TestDownloadingMasks(MasksTestCase):
    def setUp(self) -> None:
        super().setUp()
        self._cache = tempfile.TemporaryDirectory()
        self.addCleanup(self._cache.cleanup)
        self.hub = FakeHub(self._cache.name)
        patchers = [
            mock.patch.object(Others, "masks_url", OTHERS_MASKS_URL),
            mock.patch.object(constants, "HF_HUB_CACHE", self._cache.name),
            mock.patch("wildlife_datasets.datasets.core.masks.snapshot_download", self.hub.snapshot_download),
        ]
        # Older versions of huggingface_hub read the cache location when they are imported.
        if hasattr(file_download, "HF_HUB_CACHE"):
            patchers.append(mock.patch.object(file_download, "HF_HUB_CACHE", self._cache.name))
        for patcher in patchers:
            patcher.start()
            self.addCleanup(patcher.stop)

    def loaded_commit(self, masks_url: str) -> str | None:
        reader = MaskReader.from_cache(masks_url)
        if reader is None:
            return None
        return list(reader)[0]

    def test_masks_of_other_datasets_are_kept(self) -> None:
        Animals.download_masks()
        self.hub.commits.append(COMMIT_2)
        Others.download_masks()
        self.assertEqual(self.loaded_commit(MASKS_URL), COMMIT_1)
        self.assertEqual(self.loaded_commit(OTHERS_MASKS_URL), COMMIT_2)

    def test_masks_of_subclass_are_shared(self) -> None:
        AnimalsV2.download_masks()
        self.assertEqual(self.loaded_commit(MASKS_URL), COMMIT_1)

    def test_specific_revision_is_loaded(self) -> None:
        self.hub.commits.append(COMMIT_2)
        Animals.download_masks(revision=COMMIT_1)
        self.assertEqual(self.loaded_commit(MASKS_URL), COMMIT_1)

    def test_download_all_masks_replaces_revisions(self) -> None:
        self.hub.commits.append(COMMIT_2)
        Animals.download_masks(revision=COMMIT_1)
        download_all_masks()
        self.assertEqual(self.loaded_commit(MASKS_URL), COMMIT_2)
        self.assertEqual(self.loaded_commit(OTHERS_MASKS_URL), COMMIT_2)

    def test_missing_masks_raise_and_keep_version(self) -> None:
        Animals.download_masks()
        self.hub.commits.append(COMMIT_2)
        self.hub.missing.add((COMMIT_2, "data/Animals"))
        with self.assertRaisesRegex(ValueError, "No masks found"):
            Animals.download_masks()
        self.assertEqual(self.loaded_commit(MASKS_URL), COMMIT_1)

    def test_deleted_masks_are_not_loaded(self) -> None:
        Animals.download_masks()
        MaskReader.delete(MASKS_URL)
        self.assertIsNone(self.loaded_commit(MASKS_URL))

    def test_not_downloaded_masks_are_not_loaded(self) -> None:
        self.assertIsNone(self.loaded_commit(MASKS_URL))

    def test_constructor_does_not_download(self) -> None:
        Animals.download_masks()
        with mock.patch("wildlife_datasets.datasets.core.masks.snapshot_download") as snapshot_download:
            dataset = Animals(self.root, df=self.make_df())
        snapshot_download.assert_not_called()
        self.assertTrue(dataset.masks)


if __name__ == "__main__":
    unittest.main()
