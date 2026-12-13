import os
import subprocess

import numpy as np
import pandas as pd

from . import utils
from .datasets import WildlifeDataset

summary = {
    "licenses": None,
    "licenses_url": None,
    "url": "ftp://pbil.univ-lyon1.fr/pub/datasets/miele2021",
    "publication_url": "https://besjournals.onlinelibrary.wiley.com/doi/full/10.1111/2041-210X.13577",
    "cite": "miele2021revisiting",
    "animals": {"giraffe"},
    "animals_simple": "giraffes",
    "real_animals": True,
    "original_dataset": True,
    "year": 2021,
    "n_images": 1393,
    "n_images_identified": 1393,
    "n_individuals": 178,
    "wild": True,
    "clear_photos": True,
    "pose": "double",
    "unique_pattern": True,
    "from_video": True,
    "cropped": True,
    "span": "unknown",
    "size": 1719,
    "description": "",
    "processing": "Only linux: downloading",
}


class Giraffes(WildlifeDataset):
    download_mode = "auto"
    summary = summary

    @classmethod
    def _download(cls):
        url = "ftp://pbil.univ-lyon1.fr/pub/datasets/miele2021/"
        exception_text = """Download works only on Linux. Please download it manually.
            Check https://wildlifedatasets.github.io/wildlife-datasets/preprocessing#giraffes"""
        if os.name == "posix":
            subprocess.run(
                ["wget", "-rpk", "-l", "10", "-np", "-c", "--random-wait", "-U", "Mozilla", url, "-P", "."],
                check=True,
            )
        else:
            raise RuntimeError(exception_text)

    @classmethod
    def _extract(cls):
        pass

    def create_catalogue(self) -> pd.DataFrame:
        # Find all images in root
        root = self.get_root()
        data = utils.find_images(root)
        folders = data["path"].str.split(os.path.sep, expand=True)

        # Extract information from the folder structure
        clusters = folders.iloc[:, -2] == "clusters"
        data, folders = data[clusters], folders[clusters]

        # Finalize the dataframe
        df = pd.DataFrame(
            {
                "image_id": utils.create_id(data["file"]),
                "path": data["path"] + os.path.sep + data["file"],
                "identity": folders.iloc[:, -1],
                "date": data["file"].apply(lambda x: self.extract_date(x)),
            }
        )
        return self.finalize_catalogue(df)

    def extract_date(self, x):
        date = x.split("_")[1]
        if date == "None":
            return np.nan
        else:
            return f"{date[:4]}-{date[4:6]}-{date[6:]}"
