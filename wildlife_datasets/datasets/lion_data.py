import os

import pandas as pd

from .core import utils
from .core.downloads import DownloadURL
from .core.wildlife_dataset import WildlifeDataset


class LionData(DownloadURL, WildlifeDataset):
    summary = {
        "licenses": None,
        "licenses_url": None,
        "url": "https://github.com/tvanzyl/wildlife_reidentification",
        "publication_url": "https://ieeexplore.ieee.org/abstract/document/9311574",
        "cite": "dlamini2020automated",
        "animals": {"lion"},
        "animals_simple": "lions",
        "real_animals": True,
        "original_dataset": True,
        "year": 2020,
        "n_images": 740,
        "n_images_identified": 740,
        "n_individuals": 94,
        "wild": True,
        "clear_photos": True,
        "pose": "multiple",
        "unique_pattern": True,
        "from_video": False,
        "cropped": True,
        "span": "unknown",
        "size": 495,
        "description": "LionData and NyalaData contain images of lions and nyalas collected from Mara Masia project in Kenya. While images in NyalaData are relatively uniform nad show the image of the whole nyalas, LionData depict various lion details such as ears or noses.",
    }
    masks_url = "imageomics/cfr-wildlife-masks/data/LionData"
    url = "https://github.com/tvanzyl/wildlife_reidentification/archive/refs/heads/main.zip"
    archive = "main.zip"
    rmtree = "wildlife_reidentification-main/Nyala_Data_Zero"

    def create_catalogue(self) -> pd.DataFrame:
        """
        Create the catalogue DataFrame for the LionData dataset.

        Returns:
            pd.DataFrame: A dataframe containing one row per image.
            The dataframe includes columns:

                - image_id (str): Unique image identifier.
                - identity (str): Individual identity label.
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
                "identity": folders[3],
            }
        )
        return self.finalize_catalogue(df)
