import logging
import os

import pandas as pd

from .datasets import WildlifeDataset
from .downloads import DownloadKaggle

logger = logging.getLogger(__name__)

summary = {
    "licenses": "Attribution-NonCommercial-ShareAlike 4.0 International (CC BY-NC-SA 4.0)",
    "licenses_url": "https://creativecommons.org/licenses/by-nc-sa/4.0/",
    "url": "https://www.kaggle.com/datasets/roberalcaraz/baleariclizard",
    "publication_url": "https://sciety.org/articles/activity/10.21203/rs.3.rs-7302183/v1",
    "cite": "alcaraz2025rematch",
    "animals": {"balearic lizard"},
    "animals_simple": "lizards",
    "real_animals": True,
    "original_dataset": True,
    "year": 2025,
    "reported_n_total": 4619,
    "reported_n_individuals": 1009,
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


class BalearicLizard(DownloadKaggle, WildlifeDataset):
    summary = summary
    kaggle_url = "roberalcaraz/baleariclizard"
    kaggle_type = "datasets"
    root_prefix = "images"
    convert_to_png = False

    def create_catalogue(self, metadata_filename: str = "curt_metadata.csv") -> pd.DataFrame:
        """Create the catalogue DataFrame expected by WildlifeDatasets and MegaDescriptor.

        The default `metadata_filename` matches the request in the MegaDescriptor
        documentation. If the CSV is nested under a `data/` directory, the method
        transparently retries with that prefix.

        Args:
            metadata_filename: Relative path to the metadata CSV inside ``root``.

        Returns:
            pd.DataFrame: A dataframe including the following columns:

                - image_id (str): Unique identifier for each row.
                - identity (str): Identity of the depicted individual animal.
                                  If unknown, standardized to the framework’s unknown label.
                - path (str): Relative path to the image file.
                - date (datetime): Observation date. Converted to `datetime`.
        """

        # Load metadata
        root = self.get_root()
        metadata_path = os.path.join(root, metadata_filename)
        df = pd.read_csv(metadata_path)
        df = df.rename({"id": "identity"}, axis=1)
        df = df.drop(columns=["name"], errors="ignore")
        df["image_id"] = range(len(df))
        df["path"] = self.root_prefix + os.path.sep + df["path"].str[12:]  # Strip data/images/
        if self.convert_to_png:
            df["path"] = df["path"].apply(lambda x: os.path.splitext(x)[0] + ".png")

        return self.finalize_catalogue(df)


class BalearicLizardSegmented(BalearicLizard):
    download_mode = "included"
    root_prefix = "images-segmented"
    convert_to_png = True
    warning = """You are trying to download or extract a segmented dataset.
        It is already included in its non-segmented version.
        Skipping."""

    @classmethod
    def get_data(cls, *args, **kwargs):
        logger.warning(cls.warning)

    @classmethod
    def _download(cls):
        logger.warning(cls.warning)

    @classmethod
    def _extract(cls):
        logger.warning(cls.warning)
