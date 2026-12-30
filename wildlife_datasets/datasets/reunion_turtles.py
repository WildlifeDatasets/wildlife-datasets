import os

import numpy as np
import pandas as pd

from .core import utils
from .core.downloads import DownloadKaggle
from .core.wildlife_dataset import WildlifeDataset


class ReunionTurtles(DownloadKaggle, WildlifeDataset):
    summary = {
        "licenses": "Other",
        "licenses_url": "https://www.kaggle.com/datasets/wildlifedatasets/reunionturtles",
        "url": "https://www.kaggle.com/datasets/wildlifedatasets/reunionturtles",
        "publication_url": "https://www.biorxiv.org/content/10.1101/2024.09.13.612839",
        "cite": "adam2024exploiting",
        "animals": {"green turtle", "hawksbill turtle"},
        "animals_simple": "sea turtles",
        "real_animals": True,
        "original_dataset": True,
        "year": 2024,
        "n_images": 336,
        "n_images_identified": 336,
        "n_individuals": 84,
        "wild": True,
        "clear_photos": True,
        "pose": "double",
        "unique_pattern": True,
        "from_video": False,
        "cropped": True,
        "span": "4.2 years",
        "size": 32,
        "description": "This dataset consists of photographs taken between 2007 and 2024 on Reunion Island, a French territory in the Indian Ocean (21°0'S, 55°30'E), whose shallow waters are known to be a development and foraging ground for green and hawksbill turtles. Photographs were taken by recreational divers as part of a citizen science programme with no specific associated protocols (no specific viewing angle or distance). Citizens shared their photographs whenever they wished with scientists for further analysis. All photographs are turtle head profiles taken during the same encounter and are stored in the TORSOOI database.",
        "processing": "Kaggle required",
    }
    masks_url = "imageomics/cfr-wildlife-masks/data/ReunionTurtles"
    kaggle_url = "wildlifedatasets/reunionturtles"
    kaggle_type = "datasets"

    def create_catalogue(self) -> pd.DataFrame:
        """
        Create the catalogue DataFrame for the ReunionTurtles dataset.

        Returns:
            pd.DataFrame: A dataframe containing one row per image.
            The dataframe includes columns:

                - image_id (int): Unique image identifier.
                - identity (str): Individual identity label.
                - path (str): Relative path to the image file.
                - date (str): Capture date (YYYY-MM-DD).
                - encounter_id (int): Identifier of the encounter (images of one individual from one day).
                - orientation (str): Side of the head (left, right).
                - species (str): Species (Green, Hawksbill).
                - id_code (np.ndarray): Flattened ID code of the scale pattern from the original metadata.
        """
        root = self.get_root()
        data = pd.read_csv(os.path.join(root, "data.csv"))

        date = pd.to_datetime(data["Date"])
        year = date.apply(lambda x: x.year)
        path = (
            data["Species"]
            + os.path.sep
            + data["Turtle_ID"]
            + os.path.sep
            + year.astype(str)
            + os.path.sep
            + data["Photo_name"]
        )
        orientation = data["Photo_name"].apply(lambda x: os.path.splitext(x)[0].split("_")[2])
        orientation = orientation.replace({"L": "left", "R": "right"})

        # Extract and convert ID codes
        id_code = list(data["ID_Code"].apply(lambda x: x.split(";")))
        max0 = 0
        max1 = 0
        for x in id_code:
            for y in x:
                max0 = max(max0, int(y[0]))
                max1 = max(max1, int(y[1]))
        code = np.zeros((len(id_code), max0, max1), dtype=int)
        for i, x in enumerate(id_code):
            for y in x:
                code[i, int(y[0]) - 1, int(y[1]) - 1] = int(y[2])
        code = code.reshape(len(id_code), -1)

        # Finalize the dataframe
        df = pd.DataFrame(
            {
                "image_id": range(len(data)),
                "path": path,
                "identity": data["Turtle_ID"],
                "date": date.dt.strftime("%Y-%m-%d"),
                "orientation": orientation,
                "species": data["Species"],
                "id_code": list(code),
            }
        )
        df["encounter_id"] = utils.get_encounter_id(df["identity"], df["date"], self.unknown_name)
        return self.finalize_catalogue(df)
