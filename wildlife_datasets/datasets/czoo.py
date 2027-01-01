import os

import numpy as np
import pandas as pd

from .core import utils
from .core.downloads import DownloadURL
from .core.wildlife_dataset import WildlifeDataset


class CZoo(DownloadURL, WildlifeDataset):
    summary = {
        "licenses": "Other",
        "licenses_url": "https://github.com/cvjena/chimpanzee_faces/blob/master/README.md",
        "url": "https://github.com/cvjena/chimpanzee_faces",
        "publication_url": "https://link.springer.com/chapter/10.1007/978-3-319-45886-1_5",
        "cite": "freytag2016chimpanzee",
        "animals": {"chimpanzee"},
        "animals_simple": "chimpanzees",
        "real_animals": True,
        "original_dataset": True,
        "year": 2016,
        "n_images": 2109,
        "n_images_identified": 2109,
        "n_individuals": 24,
        "wild": False,
        "clear_photos": True,
        "pose": "single",
        "unique_pattern": False,
        "from_video": False,
        "cropped": True,
        "span": "unknown",
        "size": 634,
        "description": "See the description in [CTai](#ctai).",
    }
    masks_url = "imageomics/cfr-wildlife-masks/data/CZoo"
    url = "https://github.com/cvjena/chimpanzee_faces/archive/refs/heads/master.zip"
    archive = "master.zip"
    rmtree = "chimpanzee_faces-master/datasets_cropped_chimpanzee_faces/data_CTai"
    keypoint_names = ("right_eye", "left_eye", "mouth_center", "left_earlobe", "right_earlobe")

    def create_catalogue(self) -> pd.DataFrame:
        """
        Create the catalogue DataFrame for the CZoo dataset.

        Returns:
            pd.DataFrame: A dataframe containing one row per image.
            The dataframe includes columns:

                - image_id (int): Unique image identifier.
                - identity (str): Individual identity label.
                - path (str): Relative path to the image file.
                - keypoints (dict[str, tuple[float, float]]): Mapping from keypoint name (right_eye, left_eye, mouth_center, left_earlobe, right_earlobe) to its (x, y) coordinates. Missing keypoints are NaN.
                - age (int): Age of the individual.
                - age_group (str): Age group (Infant, Juvenile, SubAdult, Adult).
                - gender (str): Gender of the individual (Male, Female).
        """
        # Load information about the dataset
        root = self.get_root()
        path = os.path.join(
            "chimpanzee_faces-master",
            "datasets_cropped_chimpanzee_faces",
            "data_CZoo",
        )
        data = pd.read_csv(os.path.join(root, path, "annotations_czoo.txt"), header=None, sep=" ")

        # Extract keypoints from the information
        keypoints = data[[11, 12, 14, 15, 17, 18, 20, 21, 23, 24]].to_numpy()
        keypoints[np.isinf(keypoints)] = np.nan
        keypoints = pd.Series(list(keypoints)).apply(
            lambda kp: utils.keypoints_to_dict(kp, self.keypoint_names, values_per_point=2)
        )

        # Finalize the dataframe
        df = pd.DataFrame(
            {
                "image_id": pd.Series(range(len(data))),
                "path": path + os.path.sep + data[1],
                "identity": data[3],
                "keypoints": keypoints,
                "age": data[5],
                "age_group": data[7],
                "gender": data[9],
            }
        )
        return self.finalize_catalogue(df)
