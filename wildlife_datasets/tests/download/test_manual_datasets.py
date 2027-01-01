import tempfile
import unittest

from wildlife_datasets import datasets
from wildlife_datasets.datasets import utils


class TestManualDatasets(unittest.TestCase):
    def test_manual_datasets_raise_on_download(self):
        for cls in datasets._classes:
            if cls.download_mode != "manual":
                continue
            with self.subTest(cls=cls.__name__):
                with tempfile.TemporaryDirectory() as root:
                    with utils.data_directory(root):
                        with self.assertRaises(Exception):
                            cls._download()


if __name__ == "__main__":
    unittest.main()
