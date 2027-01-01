import os

import numpy as np
import pandas as pd

from .core.downloads import DownloadURL
from .core.wildlife_dataset import WildlifeDataset


class ZindiTurtleRecall(DownloadURL, WildlifeDataset):
    summary = {
        "licenses": "Attribution-ShareAlike 4.0 International (CC BY-SA 4.0)",
        "licenses_url": "https://creativecommons.org/licenses/by-sa/4.0/",
        "url": "https://zindi.africa/competitions/turtle-recall-conservation-challenge",
        "publication_url": None,
        "cite": "zinditurtles",
        "animals": {"sea turtle"},
        "animals_simple": "sea turtles",
        "real_animals": True,
        "original_dataset": True,
        "year": 2022,
        "n_images": 13293,
        "n_images_identified": 12803,
        "n_individuals": 2265,
        "wild": False,
        "clear_photos": True,
        "pose": "double",
        "unique_pattern": True,
        "from_video": False,
        "cropped": True,
        "span": "unknown",
        "size": 6482,
        "description": "ZindiTurtleRecall was collected through the Watamu Turtle Watch and Local Ocean Conservation. Many of the turtles in this project are turtles who have been caught as bycatch by fishermen and bought to Local Ocean Conservation for rehabilitation. Each rescued turtle is assessed, then measured, weighed and tagged. If it is in good health, the turtle is transported to the Watamu Marine National Park where it is released back into the ocean. Severely injured turtles are admitted to a rehabilitation unit. The dataset contain close-up images of turtle eays and post-ocular scutes from three different viewpoints.",
    }
    masks_url = "imageomics/cfr-wildlife-masks/data/ZindiTurtleRecall"
    downloads = [
        ("https://storage.googleapis.com/dm-turtle-recall/train.csv", "train.csv"),
        ("https://storage.googleapis.com/dm-turtle-recall/extra_images.csv", "extra_images.csv"),
        ("https://storage.googleapis.com/dm-turtle-recall/test.csv", "test.csv"),
        ("https://storage.googleapis.com/dm-turtle-recall/images.tar", "images.tar"),
    ]

    def create_catalogue(self) -> pd.DataFrame:
        """
        Create the catalogue DataFrame for the ZindiTurtleRecall dataset.

        Returns:
            pd.DataFrame: A dataframe containing one row per image.
            The dataframe includes columns:

                - image_id (str): Unique image identifier.
                - identity (str): Individual identity label.
                - path (str): Relative path to the image file.
                - orientation (str): Orientation of the turtle (left, right or top).
                - split (str): Original split (train or test), missing for extra images.
        """
        # Load information about the training images
        root = self.get_root()
        data_train = pd.read_csv(os.path.join(root, "train.csv"))
        data_train["split"] = "train"

        # Load information about the testing images
        data_test = pd.read_csv(os.path.join(root, "test.csv"))
        data_test["split"] = "test"

        # Load information about the additional images
        data_extra = pd.read_csv(os.path.join(root, "extra_images.csv"))
        data_extra["split"] = np.nan

        # Finalize the dataframe
        data = pd.concat([data_train, data_test, data_extra])
        data = data.reset_index(drop=True)
        data.loc[data["turtle_id"].isnull(), "turtle_id"] = self.unknown_name
        df = pd.DataFrame(
            {
                "image_id": data["image_id"],
                "path": "images" + os.path.sep + data["image_id"] + ".JPG",
                "identity": data["turtle_id"],
                "orientation": data["image_location"].str.lower(),
                "split": data["split"],
            }
        )
        return self.finalize_catalogue(df)
