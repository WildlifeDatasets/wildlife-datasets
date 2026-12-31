import os

import numpy as np
import pandas as pd

from .core import utils
from .core.wildlife_dataset import WildlifeDataset


class ELPephants(WildlifeDataset):
    download_mode = "manual"
    summary = {
        "licenses": "Other",
        "licenses_url": "https://inf-cv.uni-jena.de/home/research/datasets/elpephants/",
        "url": "https://inf-cv.uni-jena.de/home/research/datasets/elpephants/",
        "publication_url": "https://openaccess.thecvf.com/content_ICCVW_2019/html/CVWC/Korschens_ELPephants_A_Fine-Grained_Dataset_for_Elephant_Re-Identification_ICCVW_2019_paper.html",
        "cite": "korschens2019elpephants",
        "animals": {"elephant"},
        "animals_simple": "elephants",
        "real_animals": True,
        "original_dataset": True,
        "year": 2019,
        "n_images": 2078,
        "n_images_identified": 2078,
        "n_individuals": 274,
        "wild": True,
        "clear_photos": True,
        "pose": "multiple",
        "unique_pattern": False,
        "from_video": False,
        "cropped": False,
        "span": "14 years",
        "size": 625,
        "description": "This elephant dataset was provided by researchers from the Elephant Listening Project (ELP) at the Cornell University Ithaca, who are conducting research on forest elephants visiting the Dzanga bai clearing in the Dzanga-Ndoki National Park in the Central African Republic. It was devised for re-identification of elephants that have been documented before. The images have been taken over a range of about 15 years.",
        "processing": "Manual download",
    }
    archive = "ELPephant (elephant ID system).zip"

    @classmethod
    def _download(cls):
        exception_text = """Dataset must be downloaded manually.
            Check https://wildlifedatasets.github.io/wildlife-datasets/download_notes#elpephants"""
        raise RuntimeError(exception_text)

    @classmethod
    def _extract(cls):
        utils.extract_archive(cls.archive, delete=True)

    def create_catalogue(self) -> pd.DataFrame:
        """
        Create the catalogue DataFrame for the ELPephants dataset.

        Returns:
            pd.DataFrame: A dataframe containing one row per image.
            The dataframe includes columns:

                - image_id (str): Unique image identifier.
                - identity (int): Individual identity label.
                - path (str): Relative path to the image file.
                - date (str): Capture date and time extracted from the image metadata. If they do not
                    agree with the month in the file name, it is the first day of that month at 00:00:00.
                - encounter_id (int): Identifier of the encounter (images of one individual without a break over 30 minutes, or from one day if the time is unknown).
                - orientation (str): Side of the elephant (left, right, front).
                - split (str): Original split (train, test).
        """
        # Find all images in root
        root = self.get_root()
        data = utils.find_images(root)

        path = data["path"] + os.path.sep + data["file"]
        date_file = data["file"].apply(self.extract_date)
        date_exif = [utils.get_image_date(os.path.join(root, p), shorten=False) for p in path]
        date = [self.combine_dates(x, y) for x, y in zip(date_file, date_exif)]

        # Create the dataframe
        df = pd.DataFrame(
            {
                "image_id": utils.create_id(data["file"]),
                "path": path,
                "identity": data["file"].apply(self.extract_identity),
                "date": date,
                "orientation": data["file"].apply(self.extract_orientation),
            }
        )

        # Add training and testing split
        path_txt = utils.find_images(root, img_extensions=(".txt",))
        idx_train = np.where(path_txt["file"] == "train.txt")[0]
        idx_test = np.where(path_txt["file"] == "val.txt")[0]
        if len(idx_train) == 1 and len(idx_test) == 1:
            data_train = pd.read_csv(
                os.path.join(root, path_txt["path"].iloc[idx_train[0]], "train.txt"), header=None, sep="\t"
            )
            data_train = data_train[1].to_numpy()
            data_test = pd.read_csv(
                os.path.join(root, path_txt["path"].iloc[idx_test[0]], "val.txt"), header=None, sep="\t"
            )
            data_test = data_test[1].to_numpy()
            df["split"] = data["file"].apply(lambda x: utils.get_split(x, data_train, data_test))

        # Finalize the dataframe
        df["encounter_id"] = utils.get_encounter_id_from_date(
            df["identity"], df["date"], self.unknown_name, unknown_time="one_per_day"
        )
        return self.finalize_catalogue(df)

    def extract_identity(self, x):
        return int(x.strip().split("_")[0])

    def combine_dates(self, date_file: str | None, date_exif: str | None) -> str | None:
        # Some cameras did not have their clock set and started from 1980
        if isinstance(date_exif, str) and date_exif.startswith("1980"):
            date_exif = None
        if not isinstance(date_file, str):
            return date_exif
        if isinstance(date_exif, str) and date_exif[:7] == date_file[:7]:
            return date_exif
        return f"{date_file} 00:00:00"

    def extract_date(self, x: str) -> str | None:
        for y in x.lower().split("_")[::-1]:
            date = self.extract_date_part(y)
            if isinstance(date, str):
                return date
        return None

    def extract_date_part(self, x: str) -> str | None:
        i_end = -np.inf
        conversion = {
            "january": 1,
            "february": 2,
            "march": 3,
            "april": 4,
            "may": 5,
            "june": 6,
            "july": 7,
            "august": 8,
            "jan": 1,
            "feb": 2,
            "mar": 3,
            "apr": 4,
            "jun": 6,
            "jul": 7,
            "aug": 8,
            "sep": 9,
            "oct": 10,
            "nov": 11,
            "dec": 12,
        }
        # Extract month
        matches = [(x.find(name), name, number) for name, number in conversion.items()]
        i_last_match = np.argmax([i for i, _, _ in matches])
        if matches[i_last_match][0] == -1:
            return None
        i_end, month, _ = matches[i_last_match]
        # Extract string after month and remove extension
        year = x[i_end + len(month) :]
        year = os.path.splitext(year)[0]
        year = year.strip()
        # Extract year from the beginning or end
        if len(year) >= 4:
            if represents_int(year[:4]):
                return f"{int(year[:4])}-{conversion[month]:02d}-01"
            elif represents_int(year[-4:]):
                return f"{int(year[-4:])}-{conversion[month]:02d}-01"
        return None

    def extract_orientation(self, x):
        x = x.lower()
        for orientation in ["left", "right", "front"]:
            if orientation in x:
                return orientation
        return np.nan


def represents_int(s):
    try:
        int(s)
    except ValueError:
        return False
    else:
        return True
