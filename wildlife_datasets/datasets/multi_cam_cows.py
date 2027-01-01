import os

import pandas as pd

from .core import utils
from .core.downloads import DownloadURL
from .core.wildlife_dataset import WildlifeDataset


class MultiCamCows2024(DownloadURL, WildlifeDataset):
    summary = {
        "licenses": "Non-Commercial Government Licence for public sector information",
        "licenses_url": "https://www.nationalarchives.gov.uk/doc/non-commercial-government-licence/version/2/",
        "url": "https://data.bris.ac.uk/data/dataset/2inu67jru7a6821kkgehxg3cv2",
        "publication_url": "https://arxiv.org/abs/2410.12695",
        "cite": "yu2024multicamcows2024",
        "animals": {"Friesian cattle"},
        "animals_simple": "cows",
        "real_animals": True,
        "original_dataset": True,
        "year": 2024,
        "n_images": 101329,
        "n_images_identified": 101329,
        "n_individuals": 90,
        "wild": False,
        "clear_photos": True,
        "pose": "single",
        "unique_pattern": True,
        "from_video": True,
        "cropped": True,
        "span": "7 days",
        "size": 36500,
        "description": "See the description in [AerialCattle2017](#aerialcattle2017).",
    }
    url = "https://data.bris.ac.uk/datasets/tar/2inu67jru7a6821kkgehxg3cv2.zip"
    archive = "2inu67jru7a6821kkgehxg3cv2.zip"

    def create_catalogue(self) -> pd.DataFrame:
        """
        Create the catalogue DataFrame for the MultiCamCows2024 dataset.

        Returns:
            pd.DataFrame: A dataframe containing one row per image.
            The dataframe includes columns:

                - image_id (str): Unique image identifier.
                - identity (int): Individual identity label.
                - path (str): Relative path to the image file.
                - date (str): Capture date (YYYY-MM-DD).
                - video (str): Identifier of the video (capture day and cow).
                - frame_number (int): Frame number within the video.
                - encounter_id (int): Identifier of the individual within the video.
                - capture_device (str): Camera identifier (1, 2, 3).
        """
        data = utils.find_images(self.get_root())
        folders = data["path"].str.split(os.path.sep)
        capture_folders = folders.str[-2]
        cow_folders = folders.str[-1]
        # All seven capture folders in the release use YYYYAugDD.
        capture_dates = capture_folders.str.replace("Aug", "-08-", regex=False)

        df = pd.DataFrame(
            {
                "image_id": cow_folders + "_" + capture_folders + "_" + data["file"],
                "path": data["path"] + os.path.sep + data["file"],
                "identity": cow_folders.astype(int),
                "date": capture_dates,
                "video": capture_folders + "_" + cow_folders,
                "frame_number": data["file"].str.split("_").str[0].astype(int),
                "capture_device": data["file"].str.split("_").str[1].str.split(".").str[0],
            }
        )
        df["encounter_id"] = utils.get_encounter_id(df["identity"], df["video"], self.unknown_name)
        return self.finalize_catalogue(df)
