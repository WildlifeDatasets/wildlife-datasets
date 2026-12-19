import os

import numpy as np
import pandas as pd

from .core import utils
from .core.downloads import DownloadURL
from .core.wildlife_dataset import WildlifeDataset


class FriesianCattle2015(DownloadURL, WildlifeDataset):
    outdated_dataset = True
    summary = {
        "licenses": "Non-Commercial Government Licence for public sector information",
        "licenses_url": "https://www.nationalarchives.gov.uk/doc/non-commercial-government-licence/version/2/",
        "url": "https://data.bris.ac.uk/data/dataset/wurzq71kfm561ljahbwjhx9n3",
        "publication_url": "https://ieeexplore.ieee.org/abstract/document/7532404",
        "cite": "andrew2016automatic",
        "animals": {"Friesian cattle"},
        "animals_simple": "cows",
        "real_animals": True,
        "original_dataset": True,
        "year": 2016,
        "n_images": 193,
        "n_images_identified": 193,
        "n_individuals": 25,
        "wild": False,
        "clear_photos": True,
        "pose": "single",
        "unique_pattern": True,
        "from_video": True,
        "cropped": True,
        "span": "1 day",
        "size": 76,
        "description": "See the description in [AerialCattle2017](#aerialcattle2017).",
        "modifications": "Labels fixed",
    }
    url = "https://data.bris.ac.uk/datasets/wurzq71kfm561ljahbwjhx9n3/wurzq71kfm561ljahbwjhx9n3.zip"
    archive = "wurzq71kfm561ljahbwjhx9n3.zip"

    def create_catalogue(self) -> pd.DataFrame:
        """
        Create the catalogue DataFrame for the FriesianCattle2015 dataset.

        Returns:
            pd.DataFrame: A dataframe containing one row per image.
            The dataframe includes columns:

                - image_id (str): Unique image identifier.
                - identity (int): Individual identity label.
                - path (str): Relative path to the image file.
                - split (str): Original split (train, test).
        """
        # Find all images in root
        root = self.get_root()
        data = utils.find_images(root)
        folders = data["path"].str.split(os.path.sep, expand=True)

        # Extract information from the folder structure
        split = folders[1].replace({"Cows-testing": "test", "Cows-training": "train"})
        identity = folders[2].str.strip("Cow").astype(int)

        # Finalize the dataframe
        df = pd.DataFrame(
            {
                "image_id": utils.create_id(identity.astype(str) + split + data["file"]),
                "path": data["path"] + os.path.sep + data["file"],
                "identity": identity,
                "split": split,
            }
        )
        return self.finalize_catalogue(df)


class FriesianCattle2015v2(FriesianCattle2015):
    outdated_dataset = False

    def fix_labels(self, df: pd.DataFrame) -> pd.DataFrame:
        # Remove all identities in training as they are duplicates
        idx_remove = ["Cows-training" in path for path in df.path]
        df = df[~np.array(idx_remove)]

        # Remove specified individuals as they are duplicates
        identities_to_remove = [19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 31, 32, 33, 37]
        df = self.fix_labels_remove_identity(df, identities_to_remove)

        # Only the testing part remains
        return df.drop(columns=["split"])


class FriesianCattle2017(DownloadURL, WildlifeDataset):
    summary = {
        "licenses": "Non-Commercial Government Licence for public sector information",
        "licenses_url": "https://www.nationalarchives.gov.uk/doc/non-commercial-government-licence/version/2/",
        "url": "https://data.bris.ac.uk/data/dataset/2yizcfbkuv4352pzc32n54371r",
        "publication_url": "https://openaccess.thecvf.com/content_ICCV_2017_workshops/w41/html/Andrew_Visual_Localisation_and_ICCV_2017_paper.html",
        "cite": "andrew2017visual",
        "animals": {"Friesian cattle"},
        "animals_simple": "cows",
        "real_animals": True,
        "original_dataset": True,
        "year": 2017,
        "n_images": 940,
        "n_images_identified": 940,
        "n_individuals": 89,
        "wild": False,
        "clear_photos": True,
        "pose": "single",
        "unique_pattern": True,
        "from_video": True,
        "cropped": True,
        "span": "1 day",
        "size": 343,
        "description": "See the description in [AerialCattle2017](#aerialcattle2017).",
    }
    masks_url = "imageomics/cfr-wildlife-masks/data/FriesianCattle2017"
    url = "https://data.bris.ac.uk/datasets/2yizcfbkuv4352pzc32n54371r/2yizcfbkuv4352pzc32n54371r.zip"
    archive = "2yizcfbkuv4352pzc32n54371r.zip"

    def create_catalogue(self) -> pd.DataFrame:
        """
        Create the catalogue DataFrame for the FriesianCattle2017 dataset.

        Returns:
            pd.DataFrame: A dataframe containing one row per image.
            The dataframe includes columns:

                - image_id (str): Unique image identifier.
                - identity (int): Individual identity label.
                - path (str): Relative path to the image file.
        """
        # Find all images in root
        root = self.get_root()
        data = utils.find_images(root)
        folders = data["path"].str.split(os.path.sep, expand=True)

        # Finalize the dataframe
        df = pd.DataFrame(
            {
                "image_id": utils.create_id(data["file"]),
                "path": data["path"] + os.path.sep + data["file"],
                "identity": folders[1].astype(int),
            }
        )
        return self.finalize_catalogue(df)
