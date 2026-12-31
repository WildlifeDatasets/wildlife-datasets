import os
import shutil

import pandas as pd

from .core import utils
from .core.downloads import DownloadKaggle
from .core.wildlife_dataset import WildlifeDataset


class NOAARightWhale(DownloadKaggle, WildlifeDataset):
    summary = {
        "licenses": "Other",
        "licenses_url": "https://www.kaggle.com/c/noaa-right-whale-recognition/rules#data",
        "url": "https://www.kaggle.com/c/noaa-right-whale-recognition",
        "publication_url": None,
        "cite": "rightwhale",
        "animals": {"right whale"},
        "animals_simple": "whales",
        "real_animals": True,
        "original_dataset": True,
        "year": 2015,
        "n_images": 11469,
        "n_images_identified": 4544,
        "n_individuals": 447,
        "wild": True,
        "clear_photos": False,
        "pose": "single",
        "unique_pattern": False,
        "from_video": False,
        "cropped": False,
        "span": "10 years",
        "size": 9790,
        "description": "See the description in [HappyWhale](#happywhale).",
        "processing": "Kaggle required + terms",
    }
    masks_url = "imageomics/cfr-wildlife-masks/data/NOAARightWhale"
    kaggle_url = "noaa-right-whale-recognition"
    kaggle_type = "competitions"

    @classmethod
    def _extract(cls):
        super()._extract()
        try:
            utils.extract_archive("imgs.zip", delete=True)
            # Move misplaced image
            shutil.move("w_7489.jpg", "imgs")
            os.remove("w_7489.jpg.zip")
        except Exception:
            exception_text = """Extracting failed.
                Either the download was not completed or the Kaggle terms were not agreed with.
                Check https://wildlifedatasets.github.io/wildlife-datasets/download_notes#noaarightwhale"""
            raise RuntimeError(exception_text)

    def create_catalogue(self) -> pd.DataFrame:
        """
        Create the catalogue DataFrame for the NOAARightWhale dataset.

        Returns:
            pd.DataFrame: A dataframe containing one row per image.
            The dataframe includes columns:

                - image_id (int): Unique image identifier.
                - identity (str): Individual identity label (unknown for the test split).
                - path (str): Relative path to the image file.
                - split (str): Original split (train, test).
        """
        # Load information about the training dataset
        root = self.get_root()
        data = pd.read_csv(os.path.join(root, "train.csv"))
        df1 = pd.DataFrame(
            {
                "image_id": data["Image"].str.split(".", expand=True)[0].str.strip("w_").astype(int),
                "path": "imgs" + os.path.sep + data["Image"],
                "identity": data["whaleID"],
                "split": "train",
            }
        )

        # Load information about the testing dataset
        data = pd.read_csv(os.path.join(root, "sample_submission.csv"))
        df2 = pd.DataFrame(
            {
                "image_id": data["Image"].str.split(".", expand=True)[0].str.strip("w_").astype(int),
                "path": "imgs" + os.path.sep + data["Image"],
                "identity": self.unknown_name,
                "split": "test",
            }
        )

        # Finalize the dataframe
        df = pd.concat([df1, df2])
        return self.finalize_catalogue(df)
