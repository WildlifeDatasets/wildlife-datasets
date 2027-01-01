import os
import textwrap

import pandas as pd

from .core import utils
from .core.downloads import DownloadKaggle
from .core.wildlife_dataset import WildlifeDataset


class BalearicLizard(DownloadKaggle, WildlifeDataset):
    summary = {
        "licenses": "Attribution 4.0 International (CC BY 4.0)",
        "licenses_url": "https://creativecommons.org/licenses/by/4.0/",
        "url": "https://www.kaggle.com/datasets/roberalcaraz/baleariclizard",
        "publication_url": "https://www.nature.com/articles/s41597-026-07411-z",
        "cite": "alcaraz2026rematch",
        "animals": {"balearic lizard"},
        "animals_simple": "lizards",
        "real_animals": True,
        "original_dataset": True,
        "year": 2025,
        "n_images": 4619,
        "n_images_identified": 4619,
        "n_individuals": 1009,
        "wild": False,
        "clear_photos": True,
        "pose": "single",
        "unique_pattern": True,
        "from_video": False,
        "cropped": True,
        "span": "15 years",
        "size": 36450,
        "description": "BalearicLizard is a curated, long-term photographic dataset of the Balearic wall lizard (Podarcis lilfordi) created to support non-invasive individual re-identification, long-term ecological monitoring (capture–recapture), and computer-vision benchmarking on small-bodied reptiles. It contains 4,619 high-resolution ventral/pectoral photographs from 1,009 individually identified lizards, collected over 15 years during a systematic monitoring program (October 2010 to October2024) on Illot d’en Curt (a small islet off the southern coast of Mallorca, Balearic Islands, Spain). Each capture provides both the original oriented field photograph and a segmented crop focusing on the pectoral/anterior ventral scale pattern, which is the biometric region used for identification.",
        "processing": "Kaggle required",
    }
    masks_url = "BVRA/wildlife-datasets-annotations/masks/BalearicLizard"
    kaggle_url = "roberalcaraz/baleariclizard"
    kaggle_type = "datasets"

    def create_catalogue(self, metadata_filename: str = "curt_metadata.csv") -> pd.DataFrame:
        """Create the catalogue DataFrame expected by WildlifeDatasets and MegaDescriptor.

        The default `metadata_filename` matches the request in the MegaDescriptor
        documentation. If the CSV is nested under a `data/` directory, the method
        transparently retries with that prefix.

        Args:
            metadata_filename: Relative path to the metadata CSV inside ``root``.

        Returns:
            pd.DataFrame: A dataframe containing one row per image.
            The dataframe includes columns:

                - image_id (int): Unique identifier for each row.
                - identity (str): Identity of the depicted individual animal. If unknown, standardized to the framework’s unknown label.
                - path (str): Relative path to the image file.
                - date (str): Observation date.
                - encounter_id (int): Identifier of the encounter (images of one individual from one day).
        """

        # Load metadata
        root = self.get_root()
        metadata_path = os.path.join(root, metadata_filename)
        df = pd.read_csv(metadata_path)
        df = df.rename({"id": "identity"}, axis=1)
        df = df.drop(columns=["name"], errors="ignore")
        df["image_id"] = range(len(df))
        df["path"] = "images" + os.path.sep + df["path"].str[12:]  # Strip data/images/

        df["encounter_id"] = utils.get_encounter_id(df["identity"], df["date"], self.unknown_name)
        return self.finalize_catalogue(df)


class BalearicLizardSegmented:
    message = textwrap.dedent(
        """
        BalearicLizardSegmented was merged into BalearicLizard, which now provides the segmentation masks.
        No files need to be copied, use BalearicLizard with the same root.
        """
    ).strip()

    def __init__(self, *args, **kwargs) -> None:
        raise RuntimeError(self.message)

    @classmethod
    def get_data(cls, *args, **kwargs) -> None:
        raise RuntimeError(cls.message)
