import os
import re

import pandas as pd

from .core import utils
from .core.downloads import DownloadURL
from .core.wildlife_dataset import WildlifeDataset


def get_date(x):
    x_split = x.split("-")
    if len(x_split) != 2:
        raise ValueError(f"Date {x} could not be split into year and month_day.")
    year, month_day = x_split

    # Check whether it ends with a letter
    m = re.fullmatch(r"(\d+)([a-z]?)", month_day)
    if m is None:
        raise ValueError(f"Date {x} has an unrecognized month_day format.")

    # Convert the letter into day (no -> 1, a -> 2, b -> 3, ...)
    month = int(m.group(1))
    day_letter = m.group(2)
    day = ord(day_letter) - ord("a") + 2 if day_letter else 1

    return f"{year}-{month:02}-{day:02}"


class HulaPaintedFrogs(DownloadURL, WildlifeDataset):
    summary = {
        "licenses": "Attribution 4.0 International (CC BY 4.0)",
        "licenses_url": "https://creativecommons.org/licenses/by/4.0/",
        "url": "https://zenodo.org/records/20026776",
        "publication_url": "https://www.sciencedirect.com/science/article/pii/S1574954126003493",
        "cite": "yesharim2026near",
        "animals": {"Hula painted frog"},
        "animals_simple": "frogs",
        "real_animals": True,
        "original_dataset": True,
        "year": 2026,
        "n_images": 3640,
        "n_images_identified": 1546,
        "n_individuals": 207,
        "wild": False,
        "clear_photos": True,
        "pose": "single",
        "unique_pattern": True,
        "from_video": False,
        "cropped": True,
        "span": "11.6 years",
        "size": 7000,
        "description": "This dataset contains labeled and unlabeled images of the Hula painted frog (Latonia nigriventer), a critically endangered amphibian endemic to the Hula Valley, Israel, collected in the field across multiple observation dates to support automatic photo-identification and long-term population monitoring of the species. A subset of images was manually annotated with individual identities by domain experts, while a second subset has identities inferred using the method described in the associated publication, with individual numbering kept consistent between the two. In total, the dataset comprises 1,232 expert-labeled images, 1,691 images with inferred identities, and an additional 717 images not used in the paper's analyses, of which 314 carry expert-annotated identities and the remainder are unlabeled.",
    }
    downloads = [
        ("https://zenodo.org/records/20026776/files/extra.csv?download=1", "extra.csv"),
        ("https://zenodo.org/records/20026776/files/extra.zip?download=1", "extra.zip"),
        ("https://zenodo.org/records/20026776/files/labeled.csv?download=1", "labeled.csv"),
        ("https://zenodo.org/records/20026776/files/labeled.zip?download=1", "labeled.zip"),
        ("https://zenodo.org/records/20026776/files/unlabeled.csv?download=1", "unlabeled.csv"),
        ("https://zenodo.org/records/20026776/files/unlabeled.zip?download=1", "unlabeled.zip"),
    ]

    def create_catalogue(self) -> pd.DataFrame:
        """
        Create the catalogue DataFrame for the HulaPaintedFrogs dataset.

        This loader slightly modify the dates via the `get_date` function, which
        convert them from 2025-7 to 2025-07-01 and next days 2025-7a to 2025-07-02.
        Most days will be artificially 01.

        It loads all three subsets (labeled, unlabeled, extra), so the presented
        numbers may be slightly different from the paper.

        Returns:
            pd.DataFrame: A dataframe containing one row per image.
            The dataframe includes columns:

                - image_id (int): Unique image identifier.
                - identity (str): Individual identity label.
                - path (str): Relative path to the image file.
                - date (str): Observation month. The day is artificial (no letter -> 01, a -> 02, b -> 03).
                - encounter_id (int): Identifier of the encounter (images of one individual from one day).
                - inferred (float): identity prediction, when the true label is missing.
        """

        root = self.get_root()
        labeled = pd.read_csv(f"{root}/labeled.csv")
        labeled["path"] = "labeled" + os.path.sep + labeled["rel_path"].str.replace("/", os.path.sep)
        unlabeled = pd.read_csv(f"{root}/unlabeled.csv")
        unlabeled["path"] = "unlabeled" + os.path.sep + unlabeled["rel_path"].str.replace("/", os.path.sep)
        extra = pd.read_csv(f"{root}/extra.csv")
        extra["path"] = "extra" + os.path.sep + extra["rel_path"].str.replace("/", os.path.sep)

        df = pd.concat((labeled, unlabeled, extra), ignore_index=True)
        df["image_id"] = range(len(df))
        df["identity"] = df["label"].apply(lambda x: self.unknown_name if pd.isnull(x) else str(int(x)))
        df["date"] = df["date"].apply(get_date)
        df = df.drop(["rel_path", "label"], axis=1)
        df = df.rename({"Inferred": "inferred"}, axis=1)

        df["encounter_id"] = utils.get_encounter_id(df["identity"], df["date"], self.unknown_name)
        return self.finalize_catalogue(df)
