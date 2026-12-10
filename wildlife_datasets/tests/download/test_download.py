import os
import unittest

import pytest

from wildlife_datasets import datasets


class TestDownloadAllDatasets(unittest.TestCase):
    @pytest.fixture(autouse=True)
    def _inject_download_root(self, pytestconfig):
        self.download_root = pytestconfig.getoption("--download-root")


def _make_test(cls):
    def test(self):
        root = os.path.join(self.download_root, cls.display_name())
        cls.get_data(root)
        if cls.saved_to_system_folder:
            return

        marker = os.path.join(root, cls.download_mark_name)
        self.assertTrue(os.path.exists(marker), f"{cls.__name__}: download marker missing in {root}")
        files = set(os.listdir(root)) - {cls.download_mark_name, cls.license_file_name}
        self.assertTrue(files, f"{cls.__name__}: no data downloaded to {root}")

    return test


for _cls in datasets.names_all:
    if _cls.download_mode != "auto":
        continue
    setattr(TestDownloadAllDatasets, f"test_{_cls.__name__}", _make_test(_cls))


if __name__ == "__main__":
    unittest.main()
