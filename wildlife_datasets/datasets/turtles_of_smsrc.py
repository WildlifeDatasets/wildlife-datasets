import ast
import os

import pandas as pd

from ..detection import load_segmentation as utils_load_segmentation
from .core.downloads import DownloadINaturalist
from .core.general import Dataset_Metadata


class TurtlesOfSMSRC(DownloadINaturalist, Dataset_Metadata):
    summary = {
        "licenses": "",
        "licenses_url": "",
        "url": "https://www.inaturalist.org/projects/turtles-of-smsrc",
        "publication_url": None,
        "cite": "",
        "animals": {"Green Sea Turtle"},
        "animals_simple": "sea turtles",
        "real_animals": True,
        "original_dataset": True,
        "year": 2025,
        "n_images": 1890,
        "n_images_identified": 1890,
        "n_individuals": 601,
        "wild": True,
        "clear_photos": True,
        "pose": "multiple",
        "unique_pattern": True,
        "from_video": False,
        "cropped": False,
        "span": "1 year",
        "size": None,
        "description": "The Sharjah Marine Science Research Centre (SMSRC) has created a participatory research project aimed at documenting the occurrence, distribution, and habitat use of marine turtles along the Khor Fakkan coast. Through systematic photographic records, the project seeks to create a visual and georeferenced database of individual turtles observed by researchers, students, divers, and citizen scientists. Each turtle photograph will be tagged with location (GPS), date, and habitat type, allowing for the analysis of spatial patterns, site fidelity, and potential threats such as entanglement or pollution. Over time, the dataset will serve as a baseline for long-term monitoring and for developing awareness materials and conservation strategies for Sharjah’s marine biodiversity.",
    }
    project_id = "turtles-of-smsrc"
    metadata_fields = (
        "species_guess",
        "observed_on",
        "location",
    )

    def __init__(self, *args, load_segmentation: bool = False, **kwargs) -> None:
        self.load_segmentation = load_segmentation
        super().__init__(*args, **kwargs)

    def create_catalogue(self, *, replace_identity: list[tuple] | None = None, **kwargs) -> pd.DataFrame:
        """
        Create the catalogue DataFrame for the TurtlesOfSMSRC dataset.

        Identities listed together in `replace_identity` are merged into one.
        With `load_segmentation=True`, there is one row per detection and `image_id` gets a suffix.

        Returns:
            pd.DataFrame: A dataframe containing one row per image.
            The dataframe includes columns:

                - image_id (str): Unique image identifier.
                - identity (int): Individual identity label.
                - path (str): Relative path to the image file.
                - date (datetime): Observation date and time from iNaturalist.
                - species (str): Species guess from iNaturalist.
                - encounter_id (int): iNaturalist observation identifier.
                - latitude (float): Latitude of the observation.
                - longitude (float): Longitude of the observation.
                - bbox (list[float]): Bounding box, only with `load_segmentation=True` in the constructor.
                - segmentation (dict): Segmentation mask in the RLE format, only with `load_segmentation=True` in the constructor.
        """
        self.replace_identity = [] if replace_identity is None else replace_identity
        return super().create_catalogue(**kwargs)

    def modify_metadata(self, metadata: pd.DataFrame) -> pd.DataFrame:
        metadata["image_id"] = metadata["observation_id"].astype(str) + "_" + metadata["photo_id"].astype(str)
        metadata["identity"] = metadata["observation_id"]
        mask = ~metadata["location"].isnull()
        metadata["latitude"] = metadata.loc[mask, "location"].apply(lambda x: ast.literal_eval(x)[0]).astype(float)
        metadata["longitude"] = metadata.loc[mask, "location"].apply(lambda x: ast.literal_eval(x)[1]).astype(float)
        metadata = metadata.drop(["location", "photo_id", "photo_url"], axis=1)
        metadata = metadata.rename(
            {"observation_id": "encounter_id", "species_guess": "species", "file_name": "path", "observed_on": "date"},
            axis=1,
        )
        metadata["date"] = pd.to_datetime(metadata["date"], format="%Y-%m-%d %H:%M:%S%z")
        if self.load_segmentation:
            file_name = os.path.join(self.get_root(), "segmentation.csv")
            metadata = utils_load_segmentation(metadata, file_name)
        return metadata

    def fix_labels(self, df: pd.DataFrame) -> pd.DataFrame:
        return self.fix_labels_group_identity(df, self.replace_identity)
