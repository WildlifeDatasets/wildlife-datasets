import json
import os
import unittest

import pandas as pd

from wildlife_datasets import datasets
from wildlife_datasets.tests.real_data.test_real_datasets import SKIP_DATASETS, SNAPSHOT_PATH

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
METADATA_PATH = os.path.join(REPO_ROOT, "docs", "csv", "metadata.csv")


class TestSnapshotListing(unittest.TestCase):
    def test_snapshot_contains_exactly_names_all(self):
        with open(SNAPSHOT_PATH) as file:
            snapshot = json.load(file)
        expected = {cls.__name__ for cls in datasets.names_all if cls.__name__ not in SKIP_DATASETS}
        self.assertEqual(set(snapshot), expected)


class TestMetadataListing(unittest.TestCase):
    def test_metadata_contains_exactly_names_all(self):
        metadata = pd.read_csv(METADATA_PATH)
        expected = set()
        for cls in datasets.names_all:
            name = cls.display_name()
            if cls.download_mode != "included" and cls.summary.get("original_dataset") is not False:
                expected.add(name)
        self.assertEqual(len(metadata["dataset"]), metadata["dataset"].nunique())
        self.assertEqual(set(metadata["dataset"]), expected)
