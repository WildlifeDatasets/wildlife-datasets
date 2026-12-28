import os

import pandas as pd

from .core import utils
from .core.downloads import DownloadURL
from .core.wildlife_dataset import WildlifeDataset


class WildRaptorID(DownloadURL, WildlifeDataset):
    summary = {
        "licenses": "Attribution 4.0 International (CC BY 4.0)",
        "licenses_url": "https://creativecommons.org/licenses/by/4.0/",
        "url": "https://zenodo.org/records/16731160",
        "publication_url": "https://www.sciencedirect.com/science/article/pii/S1574954125003887",
        "cite": "guo2025individual",
        "animals": {"eagle"},
        "animals_simple": "eagles",
        "real_animals": True,
        "original_dataset": True,
        "year": 2025,
        "n_images": 14817,
        "n_images_identified": 14817,
        "n_individuals": 47,
        "wild": True,
        "clear_photos": True,
        "pose": "double",
        "unique_pattern": False,
        "from_video": True,
        "cropped": True,
        "span": "1 month",
        "size": 2600,
        "description": "The dataset was gathered using the DS-2TD91LY-AFG model PTZ camera, which can detect subjects up to 6.7 km away, making it well-suited for monitoring white-tailed eagles across wide regions. The camera provides a resolution of 1920×1080 pixels and supports multiple encoding options such as H.264, H.265, Smart264, Smart265, and MJPEG, ensuring high-quality and efficient video recording. In December 2022, a total of 131 video clips were captured, featuring 47 distinct white-tailed eagles, forming a comprehensive dataset for testing and refining the identification model. The authors proposed multiple splits based on a video-level partitioning approach.",
    }
    url = "https://zenodo.org/records/16731160/files/wild_raptor_id.zip?download=1"
    archive = "wild_raptor_id.zip"

    def create_catalogue(self) -> pd.DataFrame:
        """
        Create the catalogue DataFrame for the WildRaptorID dataset.

        Returns:
            pd.DataFrame: A dataframe containing one row per image.
            The dataframe includes columns:

                - image_id (str): Unique image identifier.
                - identity (str): Individual identity label.
                - path (str): Relative path to the image file.
                - date (str): Capture date and time parsed from the file name.
                - video (str): Identifier of the video.
                - frame_number (int): Index of the frame in the video.
                - encounter_id (int): Identifier of the individual within the video.
        """
        root = self.get_root()
        data = utils.find_images(root)
        folders = data["path"].str.split(os.path.sep, expand=True)
        n_folders = max(folders.columns)

        data["file_size"] = [os.path.getsize(os.path.join(root, x["path"], x["file"])) for _, x in data.iterrows()]
        data["identity"] = folders[n_folders].apply(lambda x: x.split("_")[0])

        # Very rough way of checking that the files with the same cols are duplicates
        cols = ["file", "identity"]
        for _, df_red in data.groupby(cols):
            if len(df_red) > 1:
                if df_red["file_size"].nunique() != 1:
                    raise ValueError("The expected duplicates are not duplicates")

        # Remove the duplicates
        data = data.drop_duplicates(subset=cols)

        # Add date
        file = data["file"].apply(lambda x: os.path.splitext(x)[0][1:-1])
        date = file.apply(lambda x: x.split("_")[0])
        date = date.apply(lambda x: f"{x[:4]}-{x[4:6]}-{x[6:8]} {x[8:10]}:{x[10:12]}:00")
        data["date"] = date

        # Add video
        data["video"] = data["identity"] + "_" + file.apply(lambda x: x.split("_")[0])
        data["frame_number"] = pd.to_numeric(file.apply(lambda x: x.split("_")[1]), errors="coerce").astype("Int64")

        # Finalize the dataframe
        data["image_id"] = data["identity"] + "_" + file
        data["path"] = data["path"] + os.path.sep + data["file"]
        data = data.drop(["file", "file_size"], axis=1)
        data["encounter_id"] = utils.get_encounter_id(data["identity"], data["video"], self.unknown_name)
        return self.finalize_catalogue(data)
