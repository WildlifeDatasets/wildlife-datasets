import os

import pandas as pd

from .core import utils
from .core.downloads import DownloadKaggle
from .core.wildlife_dataset import WildlifeDataset


class SouthernProvinceTurtles(DownloadKaggle, WildlifeDataset):
    summary = {
        "licenses": "Other",
        "licenses_url": "https://www.kaggle.com/datasets/wildlifedatasets/southernprovinceturtles",
        "url": "https://www.kaggle.com/datasets/wildlifedatasets/southernprovinceturtles",
        "publication_url": "https://www.biorxiv.org/content/10.1101/2024.09.13.612839",
        "cite": "adam2024exploiting",
        "animals": {"green turtle"},
        "animals_simple": "sea turtles",
        "real_animals": True,
        "original_dataset": True,
        "year": 2024,
        "n_images": 481,
        "n_images_identified": 481,
        "n_individuals": 51,
        "wild": True,
        "clear_photos": False,
        "pose": "double",
        "unique_pattern": True,
        "from_video": False,
        "cropped": True,
        "span": "8 days",
        "size": 55,
        "description": "SouthernProvinceTurtles is a collection of green sea turtles photos from two different sources in Southern Province, Sri Lanka. The first one comes from nesting turtles in the beaches Rekawa and Batigama, the seocnd one from multiple rescue centers in the southern coast of Sri Lanka. There is a significant shift between those two. The first source contains generally difficult photos taken with the red light in the night while the second source contains much simple photos.",
        "processing": "Kaggle required",
    }
    kaggle_url = "wildlifedatasets/southernprovinceturtles"
    kaggle_type = "datasets"

    def create_catalogue(self) -> pd.DataFrame:
        """
        Create the catalogue DataFrame for the SouthernProvinceTurtles dataset.

        Returns:
            pd.DataFrame: A dataframe containing one row per image.
            The dataframe includes columns:

                - image_id (int): Unique image identifier.
                - identity (str): Individual identity label.
                - path (str): Relative path to the image file.
                - orientation (str): Side of the turtle (left or right).
                - date (str): Capture date.
                - encounter_id (int): Identifier of the encounter extracted from the file name.
                - daytime (str): Time of the capture (day or night).
                - bbox (list[float]): Bounding box, only if present in the annotation file.
        """
        root = self.get_root()
        file_name = os.path.join(root, "annotations.csv")
        data = pd.read_csv(file_name)

        date = pd.to_datetime(data["date"], format="%Y-%m-%d")

        df = pd.DataFrame(
            {
                "image_id": range(len(data)),
                "path": "data" + os.path.sep + data["image_name"],
                "identity": data["identity"],
                "orientation": data["orientation"],
                "date": date.dt.strftime("%Y-%m-%d"),
                "daytime": data["daytime"],
            }
        )
        if "bbox_x" in data.columns:
            df["bbox"] = data[["bbox_x", "bbox_y", "bbox_width", "bbox_height"]].values.tolist()

        # The file names such as 15-2-21-L3.jpg contain the day, month, turtle within the day and photo
        # The date is added to order the encounters by time
        encounter = df["date"] + "_" + data["image_name"].str.rsplit("-", n=1).str[0]
        df["encounter_id"] = utils.get_encounter_id(df["identity"], encounter, self.unknown_name)
        return self.finalize_catalogue(df)
