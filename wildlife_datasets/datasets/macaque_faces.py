import datetime
import os

import pandas as pd

from .core import utils
from .core.downloads import DownloadURL
from .core.wildlife_dataset import WildlifeDataset


class MacaqueFaces(DownloadURL, WildlifeDataset):
    summary = {
        "licenses": "Other",
        "licenses_url": "https://github.com/clwitham/MacaqueFaces/blob/master/license.md",
        "url": "https://github.com/clwitham/MacaqueFaces",
        "publication_url": "https://www.sciencedirect.com/science/article/pii/S0165027017302637",
        "cite": "witham2018automated",
        "animals": {"rhesus macaque"},
        "animals_simple": "macaques",
        "real_animals": True,
        "original_dataset": True,
        "year": 2018,
        "n_images": 6280,
        "n_images_identified": 6280,
        "n_individuals": 34,
        "wild": False,
        "clear_photos": True,
        "pose": "single",
        "unique_pattern": False,
        "from_video": True,
        "cropped": True,
        "span": "1.4 years",
        "size": 12,
        "description": "MacaqueFaces shows the faces of group-housed rhesus macaques at a breeding facility in large indoor enclosures. To allow the care staff to identify individuals, the animals at the colony the monkeys were tattooed with an abbreviation of their ID on their chests. High definition video footage was collected. Each video was annotated with the date and group information. Faces were semi-automatically extracted from videos and random frames were selected for each individual. Only adults were included as the facial features of infants changed substantially over the one year filming period.",
    }
    masks_url = "imageomics/cfr-wildlife-masks/data/MacaqueFaces"
    downloads = [
        ("https://github.com/clwitham/MacaqueFaces/raw/master/ModelSet/MacaqueFaces.zip", "MacaqueFaces.zip"),
        (
            "https://github.com/clwitham/MacaqueFaces/raw/master/ModelSet/MacaqueFaces_ImageInfo.csv",
            "MacaqueFaces_ImageInfo.csv",
        ),
    ]
    extract_add_folder = False

    def create_catalogue(self) -> pd.DataFrame:
        """
        Create the catalogue DataFrame for the MacaqueFaces dataset.

        Returns:
            pd.DataFrame: A dataframe containing one row per image.
            The dataframe includes columns:

                - image_id (int): Unique image identifier.
                - identity (str): Individual identity label.
                - path (str): Relative path to the image file.
                - date (str): Date when the image was taken (YYYY-MM-DD).
                - encounter_id (int): Encounter identifier, one for each identity and date.
                - category (str): Image category from the original metadata (Contrast, Expression, Good, Obscured, Random, Rotated).
        """
        # Load information about the dataset
        root = self.get_root()
        data = pd.read_csv(os.path.join(root, "MacaqueFaces_ImageInfo.csv"))
        date_taken = [datetime.datetime.strptime(date, "%d-%m-%Y").strftime("%Y-%m-%d") for date in data["DateTaken"]]

        # Finalize the dataframe
        data["Path"] = data["Path"].str.replace("/", os.path.sep)
        df = pd.DataFrame(
            {
                "image_id": pd.Series(range(len(data))),
                "path": "MacaqueFaces"
                + os.path.sep
                + data["Path"].str.strip(os.path.sep)
                + os.path.sep
                + data["FileName"],
                "identity": data["ID"],
                "date": pd.Series(date_taken),
                "category": data["Category"],
            }
        )
        df["encounter_id"] = utils.get_encounter_id(df["identity"], df["date"], self.unknown_name)
        return self.finalize_catalogue(df)
