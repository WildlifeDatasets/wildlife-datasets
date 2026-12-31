import os

import pandas as pd

from .core import utils
from .core.downloads import DownloadURL
from .core.wildlife_dataset import WildlifeDataset


class SeaStarReID2023(DownloadURL, WildlifeDataset):
    summary = {
        "licenses": "Community Data License Agreement – Permissive, Version 1.0",
        "licenses_url": "https://cdla.dev/permissive-1-0/",
        "url": "https://lila.science/sea-star-re-id-2023/",
        "publication_url": "https://besjournals.onlinelibrary.wiley.com/doi/full/10.1111/2041-210X.14278",
        "cite": "wahltinez2024open",
        "animals": {"sea star"},
        "animals_simple": "sea stars",
        "real_animals": True,
        "original_dataset": True,
        "year": 2023,
        "n_images": 2187,
        "n_images_identified": 2187,
        "n_individuals": 95,
        "wild": False,
        "clear_photos": True,
        "pose": "single",
        "unique_pattern": True,
        "from_video": False,
        "cropped": True,
        "span": "9.4 months",
        "size": 1689,
        "description": "This dataset contains 1204 images of 39 individual Asterias rubens sea stars and 983 images of 56 individual Anthenea australiae sea stars. For the ASRU data set, images were taken on five distinct days. For the ANAU data set, images were taken in three locations (sunlight, shaded, naturalistic exhibit) on the same day. The photos were taken in a water tank.",
    }
    masks_url = "imageomics/cfr-wildlife-masks/data/SeaStarReID2023"
    url = "https://storage.googleapis.com/public-datasets-lila/sea-star-re-id/sea-star-re-id.zip"
    archive = "sea-star-re-id.zip"

    def create_catalogue(self) -> pd.DataFrame:
        """
        Create the catalogue DataFrame for the SeaStarReID2023 dataset.

        Returns:
            pd.DataFrame: A dataframe containing one row per image.
            The dataframe includes columns:

                - image_id (str): Unique image identifier.
                - identity (str): Individual identity label.
                - path (str): Relative path to the image file.
                - date (str): Capture date and time read from the image metadata.
                - encounter_id (int): Identifier of the encounter (images of one individual without a break over 30 minutes).
                - species (str): Species (Anthenea australiae or Asteria rubens).
        """
        root = self.get_root()
        data = utils.find_images(root)
        folders = data["path"].str.split(os.path.sep, expand=True)
        species = folders[1].str[:4].replace({"Anau": "Anthenea australiae", "Asru": "Asteria rubens"})
        path = data["path"] + os.path.sep + data["file"]
        date = [utils.get_image_date(os.path.join(root, p), shorten=False) for p in path]

        # Finalize the dataframe
        df = pd.DataFrame(
            {
                "image_id": utils.create_id(data["file"]),
                "path": path,
                "identity": folders[1],
                "species": species,
                "date": date,
            }
        )
        df["encounter_id"] = utils.get_encounter_id_from_date(df["identity"], df["date"], self.unknown_name)
        return self.finalize_catalogue(df)
