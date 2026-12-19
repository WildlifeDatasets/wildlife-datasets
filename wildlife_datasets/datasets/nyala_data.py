import os

import numpy as np
import pandas as pd

from .core import utils
from .core.downloads import DownloadURL
from .core.wildlife_dataset import WildlifeDataset


class NyalaData(DownloadURL, WildlifeDataset):
    summary = {
        "licenses": None,
        "licenses_url": None,
        "url": "https://github.com/tvanzyl/wildlife_reidentification",
        "publication_url": "https://ieeexplore.ieee.org/abstract/document/9311574",
        "cite": "dlamini2020automated",
        "animals": {"nyala"},
        "animals_simple": "nyalas",
        "real_animals": True,
        "original_dataset": True,
        "year": 2020,
        "n_images": 1942,
        "n_images_identified": 1942,
        "n_individuals": 237,
        "wild": True,
        "clear_photos": True,
        "pose": "double",
        "unique_pattern": True,
        "from_video": False,
        "cropped": False,
        "span": "unknown",
        "size": 495,
        "description": "See the description in [LionData](#liondata).",
    }
    masks_url = "imageomics/cfr-wildlife-masks/data/NyalaData"
    url = "https://github.com/tvanzyl/wildlife_reidentification/archive/refs/heads/main.zip"
    archive = "main.zip"
    rmtree = "wildlife_reidentification-main/Lion_Data_Zero"

    def create_catalogue(self) -> pd.DataFrame:
        """
        Create the catalogue DataFrame for the NyalaData dataset.

        Returns:
            pd.DataFrame: A dataframe containing one row per image.
            The dataframe includes columns:

                - image_id (str): Unique image identifier.
                - identity (int): Individual identity label.
                - path (str): Relative path to the image file.
                - orientation (str): Side of the animal (left, right).
                - split (str): Original split (train, test).
        """
        # Find all images in root
        root = self.get_root()
        data = utils.find_images(root)
        folders = data["path"].str.split(os.path.sep, expand=True)

        # Extract information from the folder structure and about orientation
        identity = folders[3].astype(int)
        orientation = np.full(len(data), np.nan, dtype=object)
        orientation[data["file"].str.contains("left")] = "left"
        orientation[data["file"].str.contains("right")] = "right"

        # Finalize the dataframe
        df = pd.DataFrame(
            {
                "image_id": utils.create_id(data["file"]),
                "path": data["path"] + os.path.sep + data["file"],
                "identity": identity,
                "orientation": orientation,
                "split": folders[2],
            }
        )
        return self.finalize_catalogue(df)
