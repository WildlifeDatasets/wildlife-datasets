import os

import pandas as pd

from .core.downloads import DownloadKaggle
from .core.utils import parse_bbox_mask
from .core.wildlife_dataset import WildlifeDataset


class CzechLynx(DownloadKaggle, WildlifeDataset):
    outdated_dataset = True
    summary = {
        "licenses": "Attribution-NonCommercial-ShareAlike 4.0 International (CC BY-NC-SA 4.0)",
        "licenses_url": "https://creativecommons.org/licenses/by-nc-sa/4.0/",
        "url": "https://www.kaggle.com/datasets/picekl/czechlynx/",
        "publication_url": "https://www.nature.com/articles/s41597-026-06853-9",
        "cite": "picek2026czechlynx",
        "animals": {"lynx"},
        "animals_simple": "lynxes",
        "real_animals": True,
        "original_dataset": True,
        "year": 2025,
        "n_images": 37440,
        "n_images_identified": 37440,
        "n_individuals": 219,
        "wild": True,
        "clear_photos": False,
        "pose": "multiple",
        "unique_pattern": True,
        "from_video": False,
        "cropped": True,
        "span": "15 years",
        "size": 13000,
    }
    kaggle_url = "picekl/czechlynx"
    kaggle_type = "datasets"

    def create_catalogue(self, split: str = "split-geo_aware") -> pd.DataFrame:
        """
        Creates a comprehensive catalogue DataFrame for the CzechLynx dataset.

        This method reads the dataset's metadata file, processes essential fields required
        by the framework, and returns a detailed dataframe containing information about
        each animal observation and its associated metadata.

        Args:
            split (str): One of the following options:
                - 'split-geo_aware': Split based on spatial location.
                - 'split-time_open': Time-aware split (open-world).
                - 'split-time_closed': Time-aware split (closed-world).
                Default is 'split-geo_aware'.

        Returns:
            pd.DataFrame: A dataframe including the following columns:

                - image_id (str): Unique identifier for each row.
                - identity (str): Identity of the depicted individual animal. If unknown, standardized to the framework’s unknown label.
                - path (str): Relative path to the image file.
                - source (str): Dataset partition or region (e.g., 'beskydy').
                - date (str): Observation date (YYYY-MM-DD).
                - relative_age (float): Age estimate relative to first appearance.
                - encounter_id (int): Unique encounter identifier.
                - coat_pattern (str): Coat pattern or marking description.
                - location (str): Specific trap or site location.
                - cell_code (str): Grid cell reference (e.g., 10km spatial cell).
                - latitude (float): Latitude of the observation point.
                - longitude (float): Longitude of the observation point.
                - capture_device (str): Unique identifier for the camera trap.
                - split (str): Split selected by the `split` argument.
                - split_geo_aware (str): Spatial split category.
                - split_time_open (str): Time-aware open-world split.
                - split_time_closed (str): Time-aware closed-world split.

        Notes:
            - The `unique_name` column is renamed to `identity` and then dropped.
            - No filtering is applied to the split; all predefined splits are kept as `split_*` columns.
            - All metadata columns are retained except explicitly replaced ones.
        """

        # Load metadata
        root = self.get_root()
        metadata_path = os.path.join(root, "metadata.csv")
        df = pd.read_csv(metadata_path)

        # Add required columns
        df["image_id"] = df.index.astype(str)
        df["identity"] = df["unique_name"]
        idx = ~df["date"].isnull()
        df.loc[idx, "date"] = df.loc[idx, "date"].apply(lambda x: str(x)[6:10] + "-" + str(x)[3:5] + "-" + str(x)[:2])
        df.drop(columns=["unique_name"], inplace=True)

        # Use the selected split as the default split and keep all splits
        split_columns = {
            "split-geo_aware": "split_geo_aware",
            "split-time_open": "split_time_open",
            "split-time_closed": "split_time_closed",
        }
        df["split"] = df[split]
        df = df.rename(columns=split_columns)
        df = df.rename(columns={"encounter": "encounter_id", "trap_id": "capture_device"})

        return self.finalize_catalogue(df)


class CzechLynxv2(CzechLynx):
    outdated_dataset = False
    summary = {
        "licenses": "Attribution 4.0 International (CC BY 4.0)",
        "licenses_url": "https://creativecommons.org/licenses/by/4.0/",
        "url": "https://www.kaggle.com/datasets/picekl/czechlynx/",
        "publication_url": "https://www.nature.com/articles/s41597-026-06853-9",
        "cite": "picek2026czechlynx",
        "animals": {"lynx"},
        "animals_simple": "lynxes",
        "real_animals": True,
        "original_dataset": True,
        "year": 2025,
        "n_images": 39760,
        "n_images_identified": 39760,
        "n_individuals": 319,
        "wild": True,
        "clear_photos": False,
        "pose": "multiple",
        "unique_pattern": True,
        "from_video": False,
        "cropped": False,
        "span": "15 years",
        "size": 11000,
        "description": "The CzechLynx dataset includes real camera-trap photographs and synthetic samples of the Eurasian lynx (Lynx lynx), organized around three computer-vision tasks: individual identification, pose estimation, and instance segmentation. It spans more than 15 years and covers two regions in Central Europe (Southwest Bohemia and the Western Carpathians).\nCzechLynx includes 39,760 camera trap images annotated with segmentation masks, identity labels, and 20-point skeletons and covers 319 unique individuals across 15 years of systematic monitoring in two geographically distinct regions: Southwest Bohemia and the Western Carpathians. To increase the data variability, we create a complementary synthetic set with more than 100k photorealistic images generated via a Unity-based pipeline and diffusion-driven text-to-texture modeling, covering diverse environments, poses, and coat-pattern variations. To allow testing generalization across spatial and temporal domains, we define three tailored evaluation protocols/splits: (i) geo-aware, (ii) time-aware open-set, and (iii) time-aware closed-set.",
        "processing": "Kaggle required",
    }

    def create_catalogue(self, split: str = "split-geo_aware") -> pd.DataFrame:
        """
        Creates a comprehensive catalogue DataFrame for the CzechLynx dataset.

        This method reads the dataset's metadata file, processes essential fields required
        by the framework, and returns a detailed dataframe containing information about
        each animal observation and its associated metadata.

        Args:
            split (str): One of the following options:
                - 'split-geo_aware': Split based on spatial location.
                - 'split-time_open': Time-aware split (open-world).
                - 'split-time_closed': Time-aware split (closed-world).
                - 'split-pose': Split for pose estimation.
                Default is 'split-geo_aware'.

        Returns:
            pd.DataFrame: A dataframe including the following columns:

                - image_id (int): Unique identifier for each row.
                - identity (str): Identity of the depicted individual animal. If unknown, standardized to the framework’s unknown label.
                - path (str): Relative path to the image file.
                - source (str): Dataset partition or region (foe_bohemia, foe_carpaths, snpa, synthetic).
                - date (str): Observation date (YYYY-MM-DD).
                - segmentation (dict): Segmentation mask for the animal.
                - keypoints (dict): Pose keypoints of the animal (head, legs, ...).
                - relative_age (float): Age estimate relative to first appearance.
                - encounter_id (int): Unique encounter identifier.
                - coat_pattern (str): Coat pattern or marking description.
                - location (str): Specific trap or site location.
                - cell_code (str): Grid cell reference (e.g., 10km spatial cell).
                - latitude (float): Latitude of the observation point.
                - longitude (float): Longitude of the observation point.
                - capture_device (str): Unique identifier for the camera trap.
                - split (str): Split selected by the `split` argument.
                - split_geo_aware (str): Spatial split category.
                - split_time_open (str): Time-aware open-world split.
                - split_time_closed (str): Time-aware closed-world split.
                - split_pose (str): Split for pose estimation.
                - real_animal (bool): Whether the image is real (True) or synthetic (False).

        Notes:
            - The `unique_name` column is renamed to `identity` and then dropped.
            - The `mask` column is renamed to `segmentation` and then dropped.
            - The `pose` column is renamed to `keypoints` and then dropped.
            - No filtering is applied to the split; all predefined splits are kept as `split_*` columns.
            - All metadata columns are retained except explicitly replaced ones.
        """

        # Load real metadata
        root = self.get_root()
        metadata_path = os.path.join(root, "CzechLynxDataset-Metadata-Real.csv")
        df1 = pd.read_csv(metadata_path)
        df1["real_animal"] = True

        # Load synthetic metadata
        metadata_path = os.path.join(root, "CzechLynxDataset-Metadata-Synthetic.csv")
        df2 = pd.read_csv(metadata_path)
        df2["real_animal"] = False

        # Merge both metadata
        df = pd.concat((df1, df2)).reset_index(drop=True)

        # Add required columns
        df["image_id"] = df.index
        df["identity"] = df["unique_name"]
        idx = ~df["date"].isnull()
        df.loc[idx, "date"] = df.loc[idx, "date"].apply(lambda x: str(x)[6:10] + "-" + str(x)[3:5] + "-" + str(x)[:2])

        # Use the selected split as the default split and keep all splits
        split_columns = {
            "split-geo_aware": "split_geo_aware",
            "split-time_open": "split_time_open",
            "split-time_closed": "split_time_closed",
            "split-pose": "split_pose",
        }
        df["split"] = df[split]
        df["segmentation"] = df["mask"].apply(parse_bbox_mask)
        df["keypoints"] = df["pose"].apply(parse_bbox_mask)
        df.drop(
            columns=[
                "unique_name",
                "mask",
                "pose",
            ],
            inplace=True,
        )
        df = df.rename(columns=split_columns)
        df = df.rename(columns={"encounter": "encounter_id", "trap_id": "capture_device"})

        return self.finalize_catalogue(df)
