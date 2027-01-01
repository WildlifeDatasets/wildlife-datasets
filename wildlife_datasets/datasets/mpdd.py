import os

import pandas as pd

from .core import utils
from .core.downloads import DownloadURL
from .core.wildlife_dataset import WildlifeDataset


class MPDD(DownloadURL, WildlifeDataset):
    download_mode = "manual"
    summary = {
        "licenses": "Attribution 4.0 International (CC BY 4.0)",
        "licenses_url": "https://creativecommons.org/licenses/by/4.0/",
        "url": "https://data.mendeley.com/datasets/v5j6m8dzhv/1",
        "publication_url": None,
        "cite": "he2023animal",
        "animals": {"dog"},
        "animals_simple": "dogs",
        "real_animals": True,
        "original_dataset": True,
        "year": 2023,
        "n_images": 1657,
        "n_images_identified": 1657,
        "n_individuals": 191,
        "wild": False,
        "clear_photos": True,
        "pose": "multiple",
        "unique_pattern": False,
        "from_video": False,
        "cropped": True,
        "span": "short",
        "size": 29.6,
        "description": "MPDD is a dataset of various dog breeds with 1657 images of 192 dogs. The dataset should be theoretically simple than most because the dogs differ significantly in size and color.",
        "processing": "Manual download",
    }
    masks_url = "imageomics/cfr-wildlife-masks/data/MPDD"
    url = "https://prod-dcd-datasets-cache-zipfiles.s3.eu-west-1.amazonaws.com/v5j6m8dzhv-1.zip"
    archive = "MPDD.zip"

    @classmethod
    def _download(cls):
        exception_text = """Dataset must be downloaded manually.
            Check https://wildlifedatasets.github.io/wildlife-datasets/download_notes#mpdd"""
        raise RuntimeError(exception_text)

    @classmethod
    def _extract(cls):
        super()._extract()
        utils.extract_archive(os.path.join("Multi-pose dog dataset", "MPDD.zip"), delete=True)

    def create_catalogue(self) -> pd.DataFrame:
        """
        Create the catalogue DataFrame for the MPDD dataset.

        Returns:
            pd.DataFrame: A dataframe containing one row per image.
            The dataframe includes columns:

                - image_id (str): Unique image identifier (file name).
                - identity (int): Individual identity label.
                - path (str): Relative path to the image file.
                - split (str): Original split (train, val, query, gallery).
        """
        root = self.get_root()
        data = utils.find_images(root)
        folders = data["path"].str.split(os.path.sep, expand=True)
        identity = data["file"].apply(lambda x: int(x.split("_")[0]))

        # Finalize the dataframe
        df = pd.DataFrame(
            {
                "image_id": data["file"],
                "path": data["path"] + os.path.sep + data["file"],
                "identity": identity,
                "split": folders[2],
            }
        )
        return self.finalize_catalogue(df)
