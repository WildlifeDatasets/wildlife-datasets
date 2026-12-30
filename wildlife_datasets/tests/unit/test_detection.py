import os
import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pandas as pd

from wildlife_datasets.datasets import WildlifeDataset
from wildlife_datasets.detection import load_segmentation, run_detection


class TestLoadSegmentation(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.file_name = os.path.join(self.tmp.name, "segmentation.csv")
        self.metadata = pd.DataFrame({"image_id": ["a", "b"], "path": ["a.jpg", "b.jpg"], "identity": [1, 2]})

    def test_no_detections(self):
        dataset = WildlifeDataset(root=self.tmp.name, df=self.metadata, check_files=False)
        model = Mock()
        model.predict.return_value = [SimpleNamespace(masks=None, names={})]
        detections = run_detection(dataset, model)
        detections.to_csv(self.file_name, index=False)

        result = load_segmentation(self.metadata, self.file_name)
        pd.testing.assert_frame_equal(result[self.metadata.columns], self.metadata)
        self.assertTrue(np.isnan(result["bbox"].tolist()).all())
        self.assertTrue(result["segmentation"].isna().all())

    def test_cached_images_without_detections(self):
        # The cache can also contain an explicit row with no box for each image.
        cols = ["image_id", "bbox_x", "bbox_y", "bbox_w", "bbox_h"]
        self.metadata.reindex(columns=cols).to_csv(self.file_name, index=False, na_rep="NA")
        result = load_segmentation(self.metadata, self.file_name)
        self.assertEqual(result["image_id"].tolist(), ["a", "b"])
        self.assertTrue(np.isnan(result["bbox"].tolist()).all())

    def test_empty_subset_and_duplicate_empty_rows(self):
        metadata = self.metadata.astype({"image_id": "string"})
        cols = ["image_id", "bbox_x", "bbox_y", "bbox_w", "bbox_h"]
        metadata.iloc[[0, 0]].reindex(columns=cols).to_csv(self.file_name, index=False)
        result = load_segmentation(metadata.iloc[:0], self.file_name)
        self.assertTrue(result.empty)
        self.assertIn("bbox", result)
        with self.assertRaisesRegex(ValueError, "multiple nan bounding boxes"):
            load_segmentation(metadata, self.file_name)

    def test_image_ids_with_and_without_boxes(self):
        for ids in (["001", "1"], ["NA", "a"], [1, 2]):
            with self.subTest(ids=ids):
                metadata = self.metadata.assign(image_id=ids)
                boxes = pd.DataFrame(
                    {"image_id": [ids[0]] * 2, "bbox_x": [1, 2], "bbox_y": 3, "bbox_w": 4, "bbox_h": 5}
                )
                boxes.to_csv(self.file_name, index=False)

                result = load_segmentation(metadata, self.file_name)
                self.assertEqual(result["path"].tolist(), ["a.jpg", "a.jpg", "b.jpg"])
                self.assertTrue(result["image_id"].is_unique)
                self.assertTrue(result["image_id"].iloc[:2].str.startswith(f"{ids[0]}_").all())
                self.assertEqual(result["image_id"].iloc[2], str(ids[1]))
                self.assertEqual(metadata["image_id"].tolist(), ids)
