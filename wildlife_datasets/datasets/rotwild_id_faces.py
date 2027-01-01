import os

import pandas as pd

from .core.downloads import DownloadKaggle
from .core.utils import keypoints_to_dict, parse_bbox_mask
from .core.wildlife_dataset import WildlifeDataset


class RotwildID_Faces(DownloadKaggle, WildlifeDataset):
    summary = {
        "licenses": "Attribution-NonCommercial-ShareAlike 4.0 International (CC BY-NC-SA 4.0)",
        "licenses_url": "https://creativecommons.org/licenses/by-nc-sa/4.0/",
        "url": "https://www.kaggle.com/datasets/jonaschu/rotwildid-faces",
        "publication_url": "",
        "cite": "",
        "animals": {"red deer"},
        "animals_simple": "deers",
        "real_animals": True,
        "original_dataset": True,
        "year": 2026,
        "n_images": 1012,
        "n_images_identified": 1012,
        "n_individuals": 59,
        "wild": True,
        "clear_photos": True,
        "pose": "single",
        "unique_pattern": False,
        "from_video": False,
        "cropped": True,
        "span": "unknown",
        "size": 183,
        "description": "A face re-identification dataset for red deer (Cervus elaphus) collected in the wild in northern Germany. The dataset is intended for training and evaluating individual-identification (re-ID) models in the metric-learning setting — given two face crops, decide whether they show the same individual.",
        "processing": "Kaggle required",
    }
    kaggle_url = "jonaschu/rotwildid-faces"
    kaggle_type = "datasets"
    keypoint_names = ("right_eye", "left_eye", "nose")

    def create_catalogue(self, image_type: str = "landmark_crop") -> pd.DataFrame:
        """
        Create the catalogue DataFrame for the RotwildID_Faces dataset.

        `image_type` must be in `("landmark_crop", "landmark_affine")`, where the latter
        contains aligned photos. See the documentation at the Kaggle website.

        The dataset contains keypoints for right eye, left eye and nose.

        Returns:
            pd.DataFrame: A dataframe containing one row per image.
            The dataframe includes columns:

                - identity (str): Individual identity label.
                - path (str): Relative path to the image file.
                - bbox (list[float]): Bounding box. Automatic use via `view="bbox"`.
                - segmentation (list[float]): Segmentation mask. Automatic use via `view="foreground_crop"`.
                - keypoints (dict[str, tuple[float, float]]): Mapping from keypoint name
                  (right_eye, left_eye, nose) to its (x, y) coordinates.
                - image_quality (int): Quality of the image (1 = excellent, 4 = poor).
        """

        root = self.get_root()

        allowed_types = ("landmark_crop", "landmark_affine")
        if image_type not in allowed_types:
            raise ValueError(f"image_type must by in {allowed_types}")

        metadata_path = os.path.join(root, image_type, "image_metadata.csv")
        metadata = pd.read_csv(metadata_path, index_col=0)
        metadata["path"] = image_type + os.path.sep + metadata["path"]
        metadata["bbox"] = metadata["bbox"].apply(parse_bbox_mask)
        metadata["keypoints"] = (
            metadata["keypoints"]
            .apply(parse_bbox_mask)
            .apply(lambda kp: keypoints_to_dict(kp, self.keypoint_names, values_per_point=2))
        )
        metadata["segmentation"] = metadata["segmentation"].apply(parse_bbox_mask)
        metadata["image_quality"] = metadata["image_quality"].map({"excellent": 1, "good": 2, "ok": 3, "poor": 4})

        return self.finalize_catalogue(metadata)
