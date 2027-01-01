import os

import pandas as pd

from .core import utils
from .core.downloads import DownloadURL
from .core.wildlife_dataset import WildlifeDataset


class DogFaceNet(DownloadURL, WildlifeDataset):
    summary = {
        "licenses": "Attribution 4.0 International (CC BY 4.0)",
        "licenses_url": "https://creativecommons.org/licenses/by/4.0/",
        "url": "https://zenodo.org/records/12578449",
        "publication_url": "https://link.springer.com/chapter/10.1007/978-3-030-29894-4_34",
        "cite": "mougeot2019deep",
        "animals": {"dog"},
        "animals_simple": "dogs",
        "real_animals": True,
        "original_dataset": True,
        "year": 2019,
        "n_images": 8363,
        "n_images_identified": 8363,
        "n_individuals": 1393,
        "wild": False,
        "clear_photos": True,
        "pose": "single",
        "unique_pattern": False,
        "from_video": False,
        "cropped": True,
        "span": "short",
        "size": 76,
        "description": "The dataset does not contain any description about its acquisition, only factual description of images.",
    }
    masks_url = "imageomics/cfr-wildlife-masks/data/DogFaceNet"
    url = "https://github.com/GuillaumeMougeot/DogFaceNet/releases/download/dataset/DogFaceNet_Dataset_224_1.zip"
    archive = "DogFaceNet_Dataset_224_1.zip"

    def create_catalogue(self) -> pd.DataFrame:
        """
        Create the catalogue DataFrame for the DogFaceNet dataset.

        Returns:
            pd.DataFrame: A dataframe containing one row per image.
            The dataframe includes columns:

                - image_id (str): Unique image identifier.
                - identity (int): Individual identity label.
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
                "identity": folders[1].astype(int),
            }
        )
        return self.finalize_catalogue(df)
