import os

import pandas as pd

from .core import utils
from .core.downloads import DownloadURL
from .core.wildlife_dataset import WildlifeDataset


class CowDataset(DownloadURL, WildlifeDataset):
    summary = {
        "licenses": "Attribution 4.0 International (CC BY 4.0)",
        "licenses_url": "https://creativecommons.org/licenses/by/4.0/",
        "url": "https://figshare.com/articles/dataset/data_set_zip/16879780",
        "publication_url": None,
        "cite": "cowdataset",
        "animals": {"cow"},
        "animals_simple": "cows",
        "real_animals": True,
        "original_dataset": True,
        "year": 2021,
        "n_images": 1485,
        "n_images_identified": 1485,
        "n_individuals": 13,
        "wild": False,
        "clear_photos": True,
        "pose": "double",
        "unique_pattern": True,
        "from_video": False,
        "cropped": False,
        "span": "3.3 months",
        "size": 4150,
        "description": "The dataset does not contain any description.",
    }
    url = "https://ndownloader.figshare.com/files/31210192"
    archive = "cow-dataset.zip"

    @classmethod
    def _extract(cls):
        super()._extract()
        # Rename the folder with non-ASCII characters
        dirs = [x for x in os.listdir() if os.path.isdir(x)]
        if len(dirs) != 1:
            raise ValueError("There should be only one directory after extracting the file.")
        os.rename(dirs[0], "images")

    def create_catalogue(self) -> pd.DataFrame:
        """
        Create the catalogue DataFrame for the CowDataset dataset.

        Returns:
            pd.DataFrame: A dataframe containing one row per image.
            The dataframe includes columns:

                - image_id (str): Unique identifier of the image.
                - identity (int): Individual cow identity label.
                - path (str): Relative path to the image file.
                - date (str): Capture date and time extracted from the image metadata.
                - encounter_id (int): Identifier of the encounter (images of one individual without a break over 30 minutes).
        """
        # Find all images in root
        root = self.get_root()
        data = utils.find_images(root)
        folders = data["path"].str.split(os.path.sep, expand=True)
        path = data["path"] + os.path.sep + data["file"]
        date = [utils.get_image_date(os.path.join(root, p), shorten=False) for p in path]

        # Finalize the dataframe
        df = pd.DataFrame(
            {
                "image_id": utils.create_id(data["file"]),
                "path": path,
                "identity": folders[1].str.strip("cow_").astype(int),
                "date": date,
            }
        )
        df["encounter_id"] = utils.get_encounter_id_from_date(df["identity"], df["date"], self.unknown_name)
        return self.finalize_catalogue(df)
