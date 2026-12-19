import io
import os

import numpy as np
import pandas as pd
from datasets import DownloadConfig, load_dataset
from datasets import Image as HFImage
from PIL import Image as PILImage

from .core import utils
from .core.downloads import DownloadHuggingFace
from .core.wildlife_dataset import WildlifeDataset


class RedBeeReID(DownloadHuggingFace, WildlifeDataset):
    summary = {
        "licenses": "Attribution-NonCommercial 4.0 International (CC BY-NC 4.0)",
        "licenses_url": "https://creativecommons.org/licenses/by-nc/4.0/",
        "url": "https://huggingface.co/datasets/megretlab/red_bee_reID",
        "publication_url": "https://openaccess.thecvf.com/content/WACV2026/papers/Meyers_One-Shot_Fine-Grained_Re-Identification_of_Paint_Marked_Honey_Bees_using_Vision_WACV_2026_paper.pdf",
        "cite": "meyers2026one",
        "animals": {"honey bees"},
        "animals_simple": "bees",
        "real_animals": True,
        "original_dataset": True,
        "year": 2026,
        "n_images": 9495,
        "n_images_identified": 9487,
        "n_individuals": 65,
        "wild": False,
        "clear_photos": True,
        "pose": "multiple",
        "unique_pattern": False,
        "from_video": True,
        "cropped": True,
        "span": "3 days",
        "size": 9495,
        "description": "RedBeeReID is a fine-grained honey bee re-identification dataset collected from 9 videos over 3 days at bee feeders. It contains 9495 cropped images of 45 red paint-marked honey bee identities across 358 tracks. The Hugging Face release provides both unrotated unmasked crops and pose-normalized, background-masked crops, with bounding boxes and 5-point pose labels.",
    }
    hf_url = "megretlab/red_bee_reID"
    image_columns = ("rotated_masked", "unrotated_unmasked")
    keypoint_names = ("head", "neck", "thorax", "waist", "tail")

    def __init__(self, *args, image_column: str = "rotated_masked", **kwargs):
        self._check_image_column(image_column)
        self.image_column = image_column
        super().__init__(*args, image_column=image_column, **kwargs)

    @classmethod
    def _download(cls, image_column: str = "rotated_masked", download_config: DownloadConfig | None = None, **kwargs):
        cls._check_image_column(image_column)
        if download_config is None:
            download_config = DownloadConfig(disable_tqdm=False, download_desc=cls.__name__)
        super()._download(download_config=download_config, **kwargs)

    @classmethod
    def _check_image_column(cls, image_column: str) -> None:
        if image_column not in cls.image_columns:
            raise ValueError(f"image_column must be one of {cls.image_columns}.")

    @staticmethod
    def _get_image_sizes(split, image_column: str) -> pd.DataFrame:
        split = split.cast_column(image_column, HFImage(decode=False))

        def get_size(image):
            if image["path"] is not None and os.path.exists(image["path"]):
                image_file = image["path"]
            else:
                image_file = io.BytesIO(image["bytes"])
            with PILImage.open(image_file) as img:
                return img.size

        sizes = [get_size(row[image_column]) for row in split]
        return pd.DataFrame(sizes, columns=["image_width", "image_height"])

    @staticmethod
    def _points_to_crop(df: pd.DataFrame, points: np.ndarray, image_column: str) -> np.ndarray:
        points = points - df[["cx", "cy"]].to_numpy()[:, None, :]

        if image_column == "rotated_masked":
            angle = np.deg2rad(-90 - df["angle"].to_numpy())
            cos = np.cos(angle)[:, None]
            sin = np.sin(angle)[:, None]
            x, y = points[..., 0], points[..., 1]
            points = np.stack([x * cos - y * sin, x * sin + y * cos], axis=2)

        points += df[["image_width", "image_height"]].to_numpy()[:, None, :] / 2
        return points

    @classmethod
    def _annotations_to_crop(cls, df: pd.DataFrame, image_column: str) -> None:
        keypoint_cols = [f"{name}_{axis}" for name in cls.keypoint_names for axis in ("x", "y")]
        keypoint_source = df[keypoint_cols].to_numpy()
        source_center_cols = ["bbox_x", "bbox_y", "bbox_width", "bbox_height"]
        bbox_source_center = df[source_center_cols].to_numpy()
        bbox_source = bbox_source_center.copy()
        bbox_source[:, :2] -= bbox_source[:, 2:] / 2

        keypoints = cls._points_to_crop(df, keypoint_source.reshape(len(df), -1, 2), image_column).reshape(len(df), -1)

        offsets = np.array([[0, 0], [1, 0], [0, 1], [1, 1]])
        corners = bbox_source[:, None, :2] + bbox_source[:, None, 2:] * offsets
        corners = cls._points_to_crop(df, corners, image_column)

        image_size = df[["image_width", "image_height"]].to_numpy()
        top_left = np.clip(corners.min(axis=1), 0, image_size)
        bottom_right = np.clip(corners.max(axis=1), 0, image_size)
        bbox = np.column_stack([top_left, bottom_right - top_left])

        df["keypoints_source"] = pd.Series(list(keypoint_source))
        df["bbox_source_center"] = pd.Series(list(bbox_source_center))
        df["bbox_source"] = pd.Series(list(bbox_source))
        df["keypoints"] = pd.Series(list(keypoints)).apply(
            lambda kp: utils.keypoints_to_dict(kp, cls.keypoint_names, values_per_point=2)
        )
        df["bbox"] = pd.Series(list(bbox))

    def create_catalogue(
        self,
        image_column: str = "rotated_masked",
        download_config: DownloadConfig | None = None,
    ) -> pd.DataFrame:
        """
        Create the catalogue DataFrame for the RedBeeReID dataset.

        Images are loaded from the Hugging Face dataset, `image_column` selects
        between `rotated_masked` and `unrotated_unmasked` crops.

        Returns:
            pd.DataFrame: A dataframe containing one row per image (crop).
            The dataframe includes columns:

                - image_id (int): Unique image identifier.
                - identity (str): Individual identity label (bee ID).
                - path (None): Always missing, images are loaded via `hf_index`.
                - bbox (list[float]): Bounding box [x, y, w, h] in the crop coordinates.
                - date (str): Capture date from the original metadata.
                - keypoints (dict[str, tuple[float, float]]): Mapping from keypoint name (head, neck, thorax, waist, tail) to its (x, y) coordinates in the crop.
                - species (str): Species name (honey bee).
                - frame_number (int): Frame number within the video.
                - encounter_id (int): Track identifier.
                - cx, cy, angle (float): Center and angle of the bee in the source frame.
                - crop_filename (str): File name of the crop.
                - image_width, image_height (int): Size of the crop.
                - keypoints_source (np.ndarray): Keypoints [x1, y1, x2, y2, ...] in the source frame coordinates.
                - bbox_source_center (np.ndarray): Bounding box [cx, cy, w, h] in the source frame.
                - bbox_source (np.ndarray): Bounding box [x, y, w, h] in the source frame.
                - hf_index (int): Index of the row in the Hugging Face dataset.
                - video (str): Identifier of the video.
                - other columns (det_id, score, video_name, *_conf, waist_visibility, ...): Original metadata fields from the Hugging Face release.
        """
        self._check_image_column(image_column)
        self.image_column = image_column
        if download_config is None:
            download_config = DownloadConfig(disable_tqdm=False, download_desc=self.__class__.__name__)
        self.dataset = load_dataset(self.hf_url, download_config=download_config)

        split = self.dataset["train"]
        metadata = split.remove_columns(list(self.image_columns)).to_pandas()
        metadata = pd.concat([metadata, self._get_image_sizes(split, image_column)], axis=1)
        self._annotations_to_crop(metadata, image_column)
        metadata["image_id"] = np.arange(len(metadata))
        metadata["identity"] = metadata["bee_id"].apply(
            lambda identity: self.unknown_name if pd.isna(identity) else str(int(identity))
        )
        metadata["path"] = np.nan
        metadata["hf_index"] = metadata["image_id"]
        metadata["species"] = "honey bee"
        metadata["video"] = metadata["crop_filename"].str.rsplit(".T", n=1).str[0]
        metadata = metadata.drop(
            columns=[
                *[f"{name}_{axis}" for name in self.keypoint_names for axis in ("x", "y")],
                *[f"{name}_visibility" for name in ("head", "neck", "thorax", "tail")],
                "bbox_x",
                "bbox_y",
                "bbox_width",
                "bbox_height",
                "global_track",
                "unique_track_hash",
                "unique_frame_hash",
                "real_crop_filename",
                "new_filepath",
                "video_key",
                "vid_num",
                "bee_id",
                "angle_src",
                "virtual",
                "crop_bee_scale",
            ]
        )
        metadata = metadata.rename(columns={"track_id": "encounter_id", "frame": "frame_number"})

        return self.finalize_catalogue(metadata)

    def get_image(self, idx):
        if not hasattr(self, "dataset"):
            self.dataset = load_dataset(self.hf_url)
        hf_index = int(self.df["hf_index"].iloc[idx])
        return self.dataset["train"][hf_index][self.image_column]
