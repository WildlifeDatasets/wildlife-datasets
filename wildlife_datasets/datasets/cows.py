import datetime
import os

import pandas as pd

from .core import utils
from .core.downloads import DownloadURL
from .core.wildlife_dataset import WildlifeDataset


class Cows2021(DownloadURL, WildlifeDataset):
    outdated_dataset = True
    summary = {
        "licenses": "Non-Commercial Government Licence for public sector information",
        "licenses_url": "https://www.nationalarchives.gov.uk/doc/non-commercial-government-licence/version/2/",
        "url": "https://data.bris.ac.uk/data/dataset/4vnrca7qw1642qlwxjadp87h7",
        "publication_url": "https://arxiv.org/abs/2105.01938",
        "cite": "gao2021towards",
        "animals": {"cow"},
        "animals_simple": "cows",
        "real_animals": True,
        "original_dataset": True,
        "year": 2021,
        "n_images": 8670,
        "n_images_identified": 8670,
        "n_individuals": 179,
        "wild": False,
        "clear_photos": True,
        "pose": "single",
        "unique_pattern": True,
        "from_video": True,
        "cropped": True,
        "span": "1 month",
        "size": 18881,
        "description": "See the description in [AerialCattle2017](#aerialcattle2017).",
        "modifications": "Labels fixed",
    }
    masks_url = "imageomics/cfr-wildlife-masks/data/Cows2021"
    url = "https://data.bris.ac.uk/datasets/tar/4vnrca7qw1642qlwxjadp87h7.zip"
    archive = "4vnrca7qw1642qlwxjadp87h7.zip"

    def create_catalogue(self) -> pd.DataFrame:
        """
        Create the catalogue DataFrame for the Cows2021 dataset.

        Returns:
            pd.DataFrame: A dataframe containing one row per image.
            The dataframe includes columns:

                - image_id (str): Unique identifier of the image.
                - identity (int): Individual cow identity label.
                - path (str): Relative path to the image file.
                - date (str): Capture timestamp extracted from the file name.
                - encounter_id (int): Identifier of the encounter (images of one individual without a break over 30 minutes).
        """
        # Find all images in root
        root = self.get_root()
        data = utils.find_images(root)
        folders = data["path"].str.split(os.path.sep, expand=True)

        # Extract information from the folder structure
        ii = (folders[2] == "Identification") & (folders[3] == "Test")
        folders = folders.loc[ii]
        data = data.loc[ii]

        # Finalize the dataframe
        df = pd.DataFrame(
            {
                "image_id": utils.create_id(data["file"]),
                "path": data["path"] + os.path.sep + data["file"],
                "identity": folders[4].astype(int),
            }
        )
        df["date"] = df["path"].apply(lambda x: self.extract_date(x))
        df["encounter_id"] = utils.get_encounter_id_from_date(df["identity"], df["date"], self.unknown_name)
        return self.finalize_catalogue(df)

    def extract_date(self, x):
        x = os.path.split(x)[1]
        if x.startswith("image_"):
            x = x[6:]
        if x[7] == "_":
            x = x[8:]
        i1 = x.find("_")
        i2 = x[i1 + 1 :].find("_")
        x = x[: i1 + i2 + 1]
        return datetime.datetime.strptime(x, "%Y-%m-%d_%H-%M-%S").strftime("%Y-%m-%d %H:%M:%S")


class Cows2021v2(Cows2021):
    outdated_dataset = False

    def fix_labels(self, df: pd.DataFrame) -> pd.DataFrame:
        # Replace the wrong identities and images
        replace_identity1 = [(164, 148), (105, 29)]
        replace_identity2 = [("image_0001226_2020-02-11_12-43-7_roi_001.jpg", 137, 107)]
        df = self.fix_labels_replace_identity(df, replace_identity1)
        df = self.fix_labels_replace_images(df, replace_identity2)

        # The encounters depend on the identities
        df["encounter_id"] = utils.get_encounter_id_from_date(df["identity"], df["date"], self.unknown_name)
        return df
