import os

import numpy as np
import pandas as pd

from .core import utils
from .core.downloads import DownloadKaggle
from .core.wildlife_dataset import WildlifeDataset


class HumpbackWhaleID(DownloadKaggle, WildlifeDataset):
    summary = {
        "licenses": "Other",
        "licenses_url": "https://www.kaggle.com/competitions/humpback-whale-identification/rules#7.-competition-data.",
        "url": "https://www.kaggle.com/competitions/humpback-whale-identification",
        "publication_url": None,
        "cite": "humpbackwhale",
        "animals": {"whale"},
        "animals_simple": "whales",
        "real_animals": True,
        "original_dataset": True,
        "year": 2019,
        "n_images": 33321,
        "n_images_identified": 15697,
        "n_individuals": 5004,
        "wild": True,
        "clear_photos": True,
        "pose": "single",
        "unique_pattern": True,
        "from_video": False,
        "cropped": True,
        "span": "very long",
        "size": 5911,
        "description": "See the description in [HappyWhale](#happywhale).",
        "processing": "Kaggle required + terms",
        "modifications": "Unknown animals renamed",
    }
    masks_url = "imageomics/cfr-wildlife-masks/data/HumpbackWhaleID"
    kaggle_url = "humpback-whale-identification"
    kaggle_type = "competitions"

    def create_catalogue(self) -> pd.DataFrame:
        """
        Create the catalogue DataFrame for the HumpbackWhaleID dataset.

        Returns:
            pd.DataFrame: A dataframe containing one row per image.
            The dataframe includes columns:

                - image_id (str): Unique image identifier.
                - identity (str): Individual identity label.
                - path (str): Relative path to the image file.
                - split (str): Original split (train, test). Test images have unknown identity.
        """
        # Load the training data
        root = self.get_root()
        data = pd.read_csv(os.path.join(root, "train.csv"))
        data.loc[data["Id"] == "new_whale", "Id"] = self.unknown_name
        df1 = pd.DataFrame(
            {
                "image_id": data["Image"].str.split(".", expand=True)[0],
                "path": "train" + os.path.sep + data["Image"],
                "identity": data["Id"],
                "split": "train",
            }
        )

        # Find all testing images
        test_files = utils.find_images(os.path.join(root, "test"))
        test_files = list(test_files["file"])
        test_files = pd.Series(np.sort(test_files))

        # Create the testing dataframe
        df2 = pd.DataFrame(
            {
                "image_id": test_files.str.split(".", expand=True)[0],
                "path": "test" + os.path.sep + test_files,
                "identity": self.unknown_name,
                "split": "test",
            }
        )

        # Finalize the dataframe
        df = pd.concat([df1, df2])
        return self.finalize_catalogue(df)
