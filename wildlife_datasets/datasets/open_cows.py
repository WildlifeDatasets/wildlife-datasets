import os

import pandas as pd

from .core import utils
from .core.downloads import DownloadURL
from .core.wildlife_dataset import WildlifeDataset


class OpenCows2020(DownloadURL, WildlifeDataset):
    summary = {
        "licenses": "Non-Commercial Government Licence for public sector information",
        "licenses_url": "https://www.nationalarchives.gov.uk/doc/non-commercial-government-licence/version/2/",
        "url": "https://data.bris.ac.uk/data/dataset/10m32xl88x2b61zlkkgz3fml17",
        "publication_url": "https://www.sciencedirect.com/science/article/pii/S0168169921001514",
        "cite": "andrew2021visual",
        "animals": {"cow"},
        "animals_simple": "cows",
        "real_animals": True,
        "original_dataset": True,
        "year": 2020,
        "n_images": 4736,
        "n_images_identified": 4736,
        "n_individuals": 46,
        "wild": False,
        "clear_photos": True,
        "pose": "double",
        "unique_pattern": True,
        "from_video": True,
        "cropped": True,
        "span": "short",
        "size": 2272,
        "description": "See the description in [AerialCattle2017](#aerialcattle2017).",
    }
    masks_url = "imageomics/cfr-wildlife-masks/data/OpenCows2020"
    url = "https://data.bris.ac.uk/datasets/tar/10m32xl88x2b61zlkkgz3fml17.zip"
    archive = "10m32xl88x2b61zlkkgz3fml17.zip"

    def create_catalogue(self) -> pd.DataFrame:
        """
        Create the catalogue DataFrame for the OpenCows2020 dataset.

        Returns:
            pd.DataFrame: A dataframe containing one row per image.
            The dataframe includes columns:

                - image_id (str): Unique image identifier.
                - identity (str): Individual identity label.
                - path (str): Relative path to the image file.
                - split (str): Original split (train, test).
        """
        # Find all images in root
        root = self.get_root()
        data = utils.find_images(root)
        folders = data["path"].str.split(os.path.sep, expand=True)

        # Select only re-identification dataset
        reid = folders[1] == "identification"
        folders, data = folders[reid], data[reid]

        # Extract information from the folder structure
        split = folders[3]
        identity = folders[4]

        # Finalize the dataframe
        df = pd.DataFrame(
            {
                "image_id": utils.create_id(identity.astype(str) + split + data["file"]),
                "path": data["path"] + os.path.sep + data["file"],
                "identity": identity,
                "split": split,
            }
        )
        return self.finalize_catalogue(df)
