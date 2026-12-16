import logging
import os
import shutil

import numpy as np
import pandas as pd

from . import utils
from .datasets import WildlifeDataset

logger = logging.getLogger(__name__)

summary = {
    "licenses": None,
    "licenses_url": None,
    "url": "https://github.com/AndreCFerreira/Bird_individualID",
    "publication_url": "https://besjournals.onlinelibrary.wiley.com/doi/full/10.1111/2041-210X.13436",
    "cite": "ferreira2020deep",
    "animals": {"sociable weaver", "zebra finch", "great tit"},
    "animals_simple": "birds",
    "real_animals": True,
    "original_dataset": True,
    "year": 2019,
    "n_images": 52434,
    "n_images_identified": 51934,
    "n_individuals": 50,
    "wild": False,
    "clear_photos": True,
    "pose": "single",
    "unique_pattern": False,
    "from_video": False,
    "cropped": False,
    "span": "15 days",
    "size": 70656,
    "description": "BirdIndividualID is a collection of three separate bird datasets: sociable weavers at Benfontein Nature Reserve in Kimberley, South Africa, wild great tits in Möggingen, Germany and captive zebra finches at the same place. The individuals of sociable weavers and great tits were fitted with PIT-tags as nestlings, or when trapped in mist-nets as adults. The collection of labelled pictures in the wild was automated by combining RFID technology, single-board computers (Raspberry Pi), Pi cameras and artificial feeders. The authors fitted RFID antenna to small perches placed in front of bird feeders filled with seeds. The RFID data logger was then directly connected to a Raspberry Pi with a camera. When the RFID data logger detected a bird, it sent the individual's PIT-tag code to the Raspberry Pi, which took a picture. The cages of captive zebra finches were divided into equally sized partitions with a net, allowing us to take pictures from individual birds without completely socially isolating them. Besides the full images, they provided segmentated images of all birds. This is the only dataset, where authors admitted that part of the labels are wrong. This stemmed from the automatic procedure of labelling, where multiple birds sometimes entered the artificial feeder and the camera took a picture of the wrong bird. They manually checked the sociable weaver images and 4.4% images were confirmed to be mislabelled.",
    "processing": "Manual download",
    "modifications": "Few images removed",
}


class BirdIndividualID(WildlifeDataset):
    download_mode = "manual"
    summary = summary
    prefix1 = "Original_pictures"
    prefix2 = "IndividualID"
    url = "https://drive.google.com/uc?id=1YT4w8yF44D-y9kdzgF38z2uYbHfpiDOA"
    archive = "ferreira_et_al_2020.zip"

    @classmethod
    def _download(cls) -> None:
        exception_text = """Dataset must be downloaded manually.
            Check https://wildlifedatasets.github.io/wildlife-datasets/preprocessing#birdindividualid"""
        raise RuntimeError(exception_text)

    @classmethod
    def _extract(cls):
        utils.extract_archive(cls.archive, delete=True)

        # Create new folder for segmented images
        folder_new = os.getcwd() + "Segmented"
        if not os.path.exists(folder_new):
            os.makedirs(folder_new)

        # Move segmented images to new folder
        folder_move = "Cropped_pictures"
        shutil.move(folder_move, os.path.join(folder_new, folder_move))

    def create_catalogue(self) -> pd.DataFrame:
        """
        Create the catalogue DataFrame for the BirdIndividualID dataset.

        Returns:
            pd.DataFrame: A dataframe containing one row per image.
            The dataframe includes columns:

                - image_id (str): Unique identifier of the image.
                - identity (str): Individual bird identity label.
                - path (str): Relative path to the image file.
                - date (str): Capture date extracted from the file name.
                - species (str): Species of the bird.
                - split (str): Original split (train, val or test).
        """
        # Find all images in root
        root = self.get_root()
        path = os.path.join(root, self.prefix1, self.prefix2)
        data = utils.find_images(path)
        folders = data["path"].str.split(os.path.sep, expand=True)

        # Remove images with multiple labels
        idx = folders[2].str.contains("_")
        data = data.loc[~idx]
        folders = folders.loc[~idx]

        # Remove some problems with the sociable_weavers/Test_dataset
        if folders.shape[1] == 4:
            idx = folders[3].isnull()
            folders.loc[~idx, 2] = folders.loc[~idx, 3]

        # Extract information from the folder structure
        split = folders[1].replace({"Test_datasets": "test", "Test": "test", "Train": "train", "Val": "val"})
        identity = folders[2]
        species = folders[0]
        date = data["file"].apply(lambda x: self.extract_date(x))

        # Finalize the dataframe
        df1 = pd.DataFrame(
            {
                "image_id": utils.create_id(split + data["file"]),
                "path": self.prefix1
                + os.path.sep
                + self.prefix2
                + os.path.sep
                + data["path"]
                + os.path.sep
                + data["file"],
                "identity": identity,
                "date": date,
                "species": species,
                "split": split,
            }
        )

        # Add images without labels
        path = os.path.join(root, self.prefix1, "New_birds")
        data = utils.find_images(path)
        species = data["path"]
        date = data["file"].apply(lambda x: self.extract_date(x))

        # Finalize the dataframe
        df2 = pd.DataFrame(
            {
                "image_id": utils.create_id(data["file"]),
                "path": self.prefix1
                + os.path.sep
                + "New_birds"
                + os.path.sep
                + data["path"]
                + os.path.sep
                + data["file"],
                "identity": self.unknown_name,
                "date": date,
                "species": species,
                "split": np.nan,
            }
        )
        df = pd.concat([df1, df2])
        return self.finalize_catalogue(df)

    def extract_date(self, x):
        x = x.replace(" ", "_")
        date = x.split("_")[-2]
        if date == "2018":
            date = f"2018-{x.split('_')[-3]}-{x.split('_')[-4]}"
        elif date == "1":
            date = x.split("_")[-3]
            date = f"20{date[4:]}-{date[2:4]}-{date[:2]}"
        elif date == "very":
            date = x.split("_")[-4]
            date = f"20{date[4:]}-{date[2:4]}-{date[:2]}"
        elif date == "feeder" or date == "feederB":
            date = f"2018-{x.split('_')[-5]}-{x.split('_')[-4]}"
        elif len(date) == 6 and date != "feeder":
            date = f"20{date[4:]}-{date[2:4]}-{date[:2]}"
        elif len(date) == 8:
            date = x.split("_")[-3]
        elif len(date) != 10:
            date = np.nan
        return date


class BirdIndividualIDSegmented(BirdIndividualID):
    download_mode = "included"
    prefix1 = "Cropped_pictures"
    prefix2 = "IndividuaID"
    warning = """You are trying to download or extract a segmented dataset.
        It is already included in its non-segmented version.
        Skipping."""

    @classmethod
    def get_data(cls, root, force=False, **kwargs):
        logger.warning(cls.warning)

    @classmethod
    def _download(cls):
        logger.warning(cls.warning)

    @classmethod
    def _extract(cls):
        logger.warning(cls.warning)
