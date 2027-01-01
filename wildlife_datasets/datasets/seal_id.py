import glob
import os
import shutil
import textwrap

import pandas as pd

from .core import utils
from .core.wildlife_dataset import WildlifeDataset


class SealID(WildlifeDataset):
    download_mode = "manual"
    summary = {
        "licenses": "Attribution 4.0 International (CC BY 4.0)",
        "licenses_url": "https://creativecommons.org/licenses/by/4.0/",
        "url": "https://doi.org/10.23729/0f4a3296-3b10-40c8-9ad3-0cf00a5a4a53",
        "publication_url": "https://www.mdpi.com/1424-8220/22/19/7602",
        "cite": "nepovinnykh2022sealid",
        "animals": {"ringed seal"},
        "animals_simple": "seals",
        "real_animals": True,
        "original_dataset": True,
        "year": 2022,
        "n_images": 2080,
        "n_images_identified": 2080,
        "n_individuals": 57,
        "wild": True,
        "clear_photos": False,
        "pose": "multiple",
        "unique_pattern": True,
        "from_video": False,
        "cropped": False,
        "span": "10 years",
        "size": 1816,
        "description": "SealID is a Saimaa ringed seals database from the Lake Saimaa in Finland. The data were collected annually during the Saimaa ringed seal molting season from 2010 to 2019 by both ordinary digital cameras during boat surveys and game camera traps. The GPS coordinates, the observation times, and the numbers of the seals were noted.  Seal images were matched by an expert using individually characteristic fur patterns. The dataset contains patches and syandard images. Patches show small patterned body parts which are sufficient for seal identification. Standard images are presented both as full images and their segmented version with seal only and black background.",
        "processing": "Download with single use token",
    }
    masks_url = "BVRA/wildlife-datasets-annotations/masks/SealID"
    prefix = "source_"
    archive = "22b5191e-f24b-4457-93d3-95797c900fc0_ui65zipk.zip"
    archive_pattern = "22b5191e-f24b-4457-93d3-95797c900fc0*.zip"

    @classmethod
    def _download(cls, url=None):
        if url is None:
            raise ValueError(
                "URL must be provided for SealID.\nCheck https://wildlifedatasets.github.io/wildlife-datasets/download_notes/#sealid"
            )
        utils.download_url(url, cls.archive)

    @classmethod
    def _extract(cls, **kwargs):
        archives = glob.glob(cls.archive_pattern)
        if len(archives) != 1:
            raise RuntimeError(
                f"Expected one archive {cls.archive_pattern} in the dataset folder, found {len(archives)}.\nCheck https://wildlifedatasets.github.io/wildlife-datasets/download_notes/#sealid"
            )
        utils.extract_archive(archives[0], delete=True)
        utils.extract_archive(os.path.join("SealID", "full images.zip"), delete=True)
        utils.extract_archive(os.path.join("SealID", "patches.zip"), delete=True)

    def create_catalogue(self) -> pd.DataFrame:
        """
        Create the catalogue DataFrame for the SealID dataset.

        Returns:
            pd.DataFrame: A dataframe containing one row per image.
            The dataframe includes columns:

                - image_id (str): Unique image identifier.
                - identity (int): Individual identity label.
                - path (str): Relative path to the image file.
                - split (str): Original re-identification split (database or query).
                - split_segmentation (str): Original segmentation split (train, val or test).
        """
        # Load information about the dataset
        root = self.get_root()
        data = pd.read_csv(os.path.join(root, "full images", "annotation.csv"))

        # Finalize the dataframe
        df = pd.DataFrame(
            {
                "image_id": data["file"].str.split(".", expand=True)[0],
                "path": "full images" + os.path.sep + self.prefix + data["reid_split"] + os.path.sep + data["file"],
                "identity": data["class_id"].astype(int),
                "split": data["reid_split"],
                "split_segmentation": data["segmentation_split"].replace(
                    {"training": "train", "testing": "test", "validation": "val"}
                ),
            }
        )
        return self.finalize_catalogue(df)


class SealIDSegmented:
    message = textwrap.dedent(
        """
        SealIDSegmented was merged into SealID, which now provides the segmentation masks.
        If you downloaded SealIDSegmented before, move its images back to SealID:

            from wildlife_datasets import datasets
            datasets.SealIDSegmented.move_to_base("data/SealIDSegmented", "data/SealID")

        Then delete the remaining folder data/SealIDSegmented manually.
        """
    ).strip()
    folders = [
        os.path.join("full images", "segmented_database"),
        os.path.join("full images", "segmented_query"),
        os.path.join("patches", "segmented"),
    ]

    def __init__(self, *args, **kwargs) -> None:
        raise RuntimeError(self.message)

    @classmethod
    def get_data(cls, *args, **kwargs) -> None:
        raise RuntimeError(cls.message)

    @classmethod
    def move_to_base(cls, root_segmented: str, root: str) -> None:
        for folder in cls.folders:
            target = os.path.join(root, folder)
            if os.path.exists(target):
                raise FileExistsError(f"{target} already exists. Nothing was moved.")
        for folder in cls.folders:
            source = os.path.join(root_segmented, folder)
            target = os.path.join(root, folder)
            shutil.move(source, target)
