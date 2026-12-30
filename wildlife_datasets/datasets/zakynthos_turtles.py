import os

import pandas as pd

from .core import utils
from .core.downloads import DownloadKaggle
from .core.wildlife_dataset import WildlifeDataset


class ZakynthosTurtles(DownloadKaggle, WildlifeDataset):
    summary = {
        "licenses": "Other",
        "licenses_url": "https://www.kaggle.com/datasets/wildlifedatasets/zakynthosturtles",
        "url": "https://www.kaggle.com/datasets/wildlifedatasets/zakynthosturtles",
        "publication_url": "https://www.biorxiv.org/content/10.1101/2024.09.13.612839",
        "cite": "adam2024exploiting",
        "animals": {"loggerhead turtle"},
        "animals_simple": "sea turtles",
        "real_animals": True,
        "original_dataset": True,
        "year": 2024,
        "n_images": 160,
        "n_images_identified": 160,
        "n_individuals": 40,
        "wild": True,
        "clear_photos": True,
        "pose": "double",
        "unique_pattern": True,
        "from_video": False,
        "cropped": False,
        "span": "2.5 years",
        "size": 826,
        "description": "See the description in [SeaTurtleID2022](#seaturtleid2022).",
        "processing": "Kaggle required",
    }
    masks_url = "imageomics/cfr-wildlife-masks/data/ZakynthosTurtles"
    kaggle_url = "wildlifedatasets/zakynthosturtles"
    kaggle_type = "datasets"

    def create_catalogue(self) -> pd.DataFrame:
        """
        Create the catalogue DataFrame for the ZakynthosTurtles dataset.

        Returns:
            pd.DataFrame: A dataframe containing one row per image.
            The dataframe includes columns:

                - image_id (int): Unique image identifier.
                - identity (str): Individual identity label.
                - path (str): Relative path to the image file.
                - bbox (list[int]): Bounding box.
                - date (str): Capture date.
                - encounter_id (int): Identifier of the encounter (images of one individual from one day).
                - orientation (str): Side of the turtle (left or right).
        """
        root = self.get_root()
        data = pd.read_csv(os.path.join(root, "annotations.csv"))
        bbox = pd.read_csv(os.path.join(root, "bbox.csv"))
        data = utils.merge_one_to_one(data, bbox, left_on="path", right_on="image_name")

        dates = data["date"].str.split("_")
        dates = dates.apply(lambda x: x[2] + "-" + x[1] + "-" + x[0])
        df = pd.DataFrame(
            {
                "image_id": range(len(data)),
                "path": "images/" + data["path"],
                "identity": data["identity"],
                "date": dates,
                "orientation": data["orientation"],
                "bbox": data[["bbox_x", "bbox_y", "bbox_width", "bbox_height"]].values.tolist(),
            }
        )
        df["encounter_id"] = utils.get_encounter_id(df["identity"], df["date"], self.unknown_name)
        return self.finalize_catalogue(df)
