import os

import numpy as np
import pandas as pd
from PIL import Image

from .core import utils
from .core.downloads import DownloadKaggle
from .core.wildlife_dataset import WildlifeDataset


class PrimFace(DownloadKaggle, WildlifeDataset):
    summary = {
        "licenses": "Other",
        "licenses_url": "https://www.kaggle.com/datasets/wildlifedatasets/primface",
        "url": "https://www.kaggle.com/datasets/wildlifedatasets/primface",
        "publication_url": None,
        "cite": "primface",
        "animals": {"rhesus monkey", "japanese monkey", "chimpanzee"},
        "animals_simple": "monkeys",
        "real_animals": True,
        "original_dataset": True,
        "year": 2012,
        "n_images": 1282,
        "n_images_identified": 1282,
        "n_individuals": 68,
        "wild": False,
        "clear_photos": True,
        "pose": "single",
        "unique_pattern": False,
        "from_video": False,
        "cropped": True,
        "span": "short",
        "size": 3700,
        "description": "The database covers various species of non-human primates: rhesus and Japanese monkeys, chimpanzees, and common marmosets. For individual animals, there are multiple pictures with various views, illuminations, and facial expressions.",
        "processing": "Kaggle required",
    }
    kaggle_url = "wildlifedatasets/primface"
    kaggle_type = "datasets"

    def create_catalogue(self) -> pd.DataFrame:
        """
        Create the catalogue DataFrame for the PrimFace dataset.

        Returns:
            pd.DataFrame: A dataframe containing one row per image.
            The dataframe includes columns:

                - image_id (str): Unique image identifier (file name).
                - identity (str): Individual identity label.
                - path (str): Relative path to the image file.
                - species (str): Species (chimpanzee, japanese monkey, rhesus monkey).
        """
        # Find all images in root
        root = self.get_root()
        data = utils.find_images(root)

        # Finalize the dataframe
        species = {"c": "chimpanzee", "j": "japanese monkey", "r": "rhesus monkey"}
        df = pd.DataFrame(
            {
                "image_id": data["file"].apply(lambda x: os.path.splitext(x)[0]),
                "path": data["path"] + os.path.sep + data["file"],
                "identity": data["file"].apply(lambda x: x.split("_")[0]),
                "species": data["file"].apply(lambda x: species[x[0]]),
            }
        )
        return self.finalize_catalogue(df)

    def load_image(self, path: str) -> Image.Image:
        """Load an image with `path`. Need to write this because PIL loads (w,h,4), where the last channel is transparency.

        Args:
            path (str): Path to the image.

        Returns:
            Loaded image.
        """

        img = Image.open(path)
        return Image.fromarray(np.array(img)[:, :, :3])
