import os

import numpy as np
import pandas as pd

from .core import utils
from .core.downloads import DownloadURL
from .core.wildlife_dataset import WildlifeDataset


class CTai(DownloadURL, WildlifeDataset):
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
        "n_images": 5078,
        "n_images_identified": 4662,
        "n_individuals": 71,
        "wild": True,
        "clear_photos": True,
        "pose": "single",
        "unique_pattern": False,
        "from_video": False,
        "cropped": True,
        "span": "unknown",
        "size": 634,
        "description": "CTai and CZoo datasets contain cropped chimpanzee faces. CZoo originates from a collaboration of the authors with animal researchers in Leipzig. Provided images are of high quality, are well exposed, and are taken without strong blurring artifacts. The images are complemented by biologically meaningful keypoints (centers of eyes, mouth, and earlobes) together with information about age and gender. CTai consists of recordings of chimpanzees living in the Taï National Park in Côte d'Ivoire. The image quality differs heavily and the annotation quality of additional information is not as high as for CZoo. CTai contains typos in six individuals (such as Woodstiock instead of the correct Woodstock), which we corrected. The unknown individuals were labelled as *Adult*, which we fixed as well.",
        "modifications": "Labels fixed",
    }
    masks_url = "imageomics/cfr-wildlife-masks/data/CTai"
    url = "https://github.com/cvjena/chimpanzee_faces/archive/refs/heads/master.zip"
    archive = "master.zip"
    rmtree = "chimpanzee_faces-master/datasets_cropped_chimpanzee_faces/data_CZoo"
    keypoint_names = ("right_eye", "left_eye", "mouth_center", "left_earlobe", "right_earlobe")

    def create_catalogue(self) -> pd.DataFrame:
        """
        Create the catalogue DataFrame for the CTai dataset.

        Returns:
            pd.DataFrame: A dataframe containing one row per image.
            The dataframe includes columns:

                - image_id (int): Unique identifier of the image.
                - identity (str): Individual chimpanzee identity label.
                - path (str): Relative path to the image file.
                - keypoints (dict[str, tuple[float, float]]): Mapping from keypoint name (right_eye, left_eye, mouth_center, left_earlobe, right_earlobe) to its (x, y) coordinates.
                - age (float): Age of the individual.
                - age_group (str): Age group (e.g. Infant, Juvenile, Adult).
                - gender (str): Gender of the individual (Male, Female or Unknown).
        """
        # Load information about the dataset
        root = self.get_root()
        path = os.path.join(
            "chimpanzee_faces-master",
            "datasets_cropped_chimpanzee_faces",
            "data_CTai",
        )
        data = pd.read_csv(os.path.join(root, path, "annotations_ctai.txt"), header=None, sep=" ")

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

    def fix_labels(self, df: pd.DataFrame) -> pd.DataFrame:
        # Replace the wrong identities
        replace_identity = [
            ("Adult", self.unknown_name),
            ("Akouba", "Akrouba"),
            ("Freddy", "Fredy"),
            ("Ibrahiim", "Ibrahim"),
            ("Liliou", "Lilou"),
            ("Wapii", "Wapi"),
            ("Woodstiock", "Woodstock"),
        ]
        return self.fix_labels_replace_identity(df, replace_identity)
