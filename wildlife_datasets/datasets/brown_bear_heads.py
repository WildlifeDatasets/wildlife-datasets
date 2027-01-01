import os

import numpy as np
import pandas as pd

from .core import utils
from .core.downloads import DownloadKaggle
from .core.wildlife_dataset import WildlifeDataset


class BrownBearHeads(DownloadKaggle, WildlifeDataset):
    summary = {
        "licenses": "Attribution-NonCommercial-ShareAlike 4.0 International (CC BY-NC-SA 4.0)",
        "licenses_url": "https://creativecommons.org/licenses/by-nc-sa/4.0/",
        "url": "https://www.kaggle.com/datasets/picekl/brown-bear-heads",
        "publication_url": "https://doi.org/10.1016/j.cub.2025.12.022",
        "cite": "rosenberg2026individual",
        "animals": {"brown bear"},
        "animals_simple": "bears",
        "real_animals": True,
        "original_dataset": True,
        "year": 2026,
        "n_images": 72939,
        "n_images_identified": 72939,
        "n_individuals": 109,
        "wild": True,
        "clear_photos": True,
        "pose": "multiple",
        "unique_pattern": False,
        "from_video": False,
        "cropped": True,
        "span": "5.1 years",
        "size": 6740,
        "description": "BrownBearHeads is a longitudinal brown bear re-identification dataset collected at McNeil River State Game Sanctuary in Alaska, USA, between 2017 and 2022. It contains 72,940 head images of 109 known wild brown bears photographed across multiple years, viewpoints, and seasonal appearance changes such as fur shedding and substantial weight gain.\nThis provided version is re-distributed through the Kaggle reupload with a unified `metadata.csv` and standardized split columns. For details see `scripts/BrownBearHeads`.",
        "processing": "Kaggle required",
        "modifications": "Kaggle reupload with unified metadata and standardized splits. See `scripts/BrownBearHeads/`",
    }
    masks_url = "imageomics/cfr-wildlife-masks/data/BrownBearHeads"
    kaggle_url = "picekl/brown-bear-heads"
    kaggle_type = "datasets"
    head_keypoints_file = "head_keypoints.csv"

    @staticmethod
    def parse_keypoints(keypoints: pd.DataFrame) -> pd.DataFrame:
        point_indices = sorted({int(column.split("_")[1]) for column in keypoints.columns if column.endswith("_x")})
        names = [f"keypoint_{point_index:02d}" for point_index in point_indices]

        def build_entry(row: pd.Series) -> dict:
            entry = {}
            for name, point_index in zip(names, point_indices):
                x = row[f"keypoint_{point_index:02d}_x"]
                y = row[f"keypoint_{point_index:02d}_y"]
                if pd.isna(x) or pd.isna(y):
                    continue
                score = row[f"keypoint_{point_index:02d}_score"]
                entry[name] = (float(x), float(y), float(score) if not pd.isna(score) else np.nan)
            return entry

        return pd.DataFrame(
            {
                "path": keypoints["path"],
                "keypoints": [build_entry(row) for _, row in keypoints.iterrows()],
                "min_keypoint_score": keypoints["min_keypoint_score"],
                "mean_keypoint_score": keypoints["mean_keypoint_score"],
                "n_out_of_bounds_keypoints": keypoints["n_out_of_bounds_keypoints"],
            }
        )

    def create_catalogue(self, load_keypoints: bool = False) -> pd.DataFrame:
        """
        Create the catalogue DataFrame for the prepared BrownBearHeads dataset.

        This loader expects the Kaggle reupload prepared for Wildlife Datasets.
        Unlike the original raw BrownBear_ReID release, the prepared version
        already provides a unified `metadata.csv`, so the catalogue can be
        loaded directly without reconstructing split membership from the
        original experiment CSV files.

        Returns:
            pd.DataFrame: A dataframe containing one row per prepared image.
            The dataframe is expected to include columns such as:

                - identity (str): Individual brown bear identity label.
                - path (str): Relative path to the prepared image file.
                - width (int): Resized image width.
                - height (int): Resized image height.
                - width_original (int): Original image width before resizing.
                - height_original (int): Original image height before resizing.
                - date (str): Observation timestamp.
                - encounter_id (int): Identifier of the encounter (images of one individual without a break over 30 minutes).
                - capture_device (str): Camera model.
                - split_2017 ... split_2022 (str): Original yearly split roles.
                - split_ood (str): Standardized out-of-distribution split.
                - split_iid (str): Standardized in-distribution split.
                - image_id (int): Stable image identifier.
                - species (str): Added automatically as `brown bear` if missing.
                - keypoints (dict[str, tuple[float, float, float]], optional): Mapping from keypoint name (keypoint_00, keypoint_01, ...) to its (x, y, score) coordinates and model confidence, loaded from `head_keypoints.csv` when `load_keypoints=True`. Points with missing (x, y) are omitted.
                - min_keypoint_score (float, optional): Minimum keypoint confidence, loaded when `load_keypoints=True`.
                - mean_keypoint_score (float, optional): Mean keypoint confidence, loaded when `load_keypoints=True`.
                - n_out_of_bounds_keypoints (int, optional): Number of keypoints outside the image, loaded when `load_keypoints=True`.
        """

        root = self.get_root()
        df = pd.read_csv(os.path.join(root, "metadata.csv"), low_memory=False)
        if "image_id" not in df.columns:
            df["image_id"] = range(len(df))

        if load_keypoints:
            keypoints = pd.read_csv(os.path.join(root, self.head_keypoints_file), low_memory=False)
            keypoints = self.parse_keypoints(keypoints)
            df = df.merge(keypoints, on="path", how="left")

        if "species" not in df.columns:
            df["species"] = "brown bear"
        df = df.drop(columns=["year"], errors="ignore").rename(columns={"camera": "capture_device"})

        if "date" in df.columns:
            df["encounter_id"] = utils.get_encounter_id_from_date(df["identity"], df["date"], self.unknown_name)
        return self.finalize_catalogue(df)
