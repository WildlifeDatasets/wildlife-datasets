import os

import pandas as pd

from .core import utils
from .core.downloads import DownloadURL
from .core.wildlife_dataset import WildlifeDataset


class PolarBearVidID(DownloadURL, WildlifeDataset):
    summary = {
        "licenses": "Creative Commons Attribution 4.0 International",
        "licenses_url": "https://creativecommons.org/licenses/by/4.0/legalcode",
        "url": "https://zenodo.org/records/7564529",
        "publication_url": "https://www.mdpi.com/2076-2615/13/5/801",
        "cite": "zuerl2023polarbearvidid",
        "animals": {"polar bear"},
        "animals_simple": "polar bears",
        "real_animals": True,
        "original_dataset": True,
        "year": 2023,
        "n_images": 138363,
        "n_images_identified": 138363,
        "n_individuals": 13,
        "wild": False,
        "clear_photos": True,
        "pose": "multiple",
        "unique_pattern": False,
        "from_video": True,
        "cropped": True,
        "span": "short",
        "size": 1501,
        "description": "PolarBearVidID is a dataset of 13 individual polar bears from 6 German zoos. The photos are extracted from 1431 video sequences at 12.5 fps totalling around 138 thousand images. Since the cameras were stationary, the background was cropped to prevent background overfitting.",
    }
    masks_url = "imageomics/cfr-wildlife-masks/data/PolarBearVidID"
    url = "https://zenodo.org/records/7564529/files/PolarBearVidID.zip?download=1"
    archive = "PolarBearVidID.zip"

    def create_catalogue(self) -> pd.DataFrame:
        """
        Create the catalogue DataFrame for the PolarBearVidID dataset.

        Returns:
            pd.DataFrame: A dataframe containing one row per image.
            The dataframe includes columns:

                - image_id (str): Unique image identifier (file name).
                - identity (str): Individual identity label (name of the bear).
                - path (str): Relative path to the image file.
                - video (str): Identifier of the video.
                - frame_number (int): Frame number within the video.
                - encounter_id (int): Identifier of the individual within the video.
                - capture_device (str): Camera identifier (C01, C02, C03).
                - gender (str): Sex of the individual (female, male).
                - birth (int): Year of birth of the individual.
                - location (str): Zoo where the individual was recorded.
        """
        root = self.get_root()
        metadata = pd.read_csv(os.path.join(root, "animal_db.csv"))
        data = utils.find_images(root)

        # Finalize the dataframe
        df = pd.DataFrame(
            {
                "image_id": data["file"].apply(lambda x: os.path.splitext(x)[0]),
                "path": data["path"] + os.path.sep + data["file"],
                "video": data["file"].str[:10],
                "frame_number": data["file"].str[11:14].astype(int),
                "capture_device": data["file"].str[3:6],
                "id": data["path"].astype(int),
            }
        )
        df = pd.merge(df, metadata, on="id", how="left")
        df.rename({"name": "identity", "sex": "gender", "zoo": "location"}, axis=1, inplace=True)
        df = df.drop(["id", "tracklets", "type"], axis=1)
        df["encounter_id"] = utils.get_encounter_id(df["identity"], df["video"], self.unknown_name)
        return self.finalize_catalogue(df)
