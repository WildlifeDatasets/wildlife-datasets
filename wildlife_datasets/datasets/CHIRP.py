import glob
import json
import os

import numpy as np
import pandas as pd
import pycocotools.mask as mask_coco

from .core import utils
from .core.downloads import DownloadURL
from .core.wildlife_dataset import WildlifeDataset


class CHIRP(DownloadURL, WildlifeDataset):
    download_mode = "manual"
    summary = {
        "licenses": "custom license",
        "licenses_url": "https://edmond.mpg.de/file.xhtml?fileId=345213&version=2.0&toolType=PREVIEW",
        "url": "https://doi.org/10.17617/3.GVO4LG",
        "publication_url": "https://openaccess.thecvf.com/content/CVPR2026/papers/Chan_CHIRP_dataset_towards_long-term_individual-level_behavioral_monitoring_of_bird_populations_CVPR_2026_paper.pdf",
        "cite": "chan2026chirp",
        "animals": {"Siberian Jay"},
        "animals_simple": "birds",
        "real_animals": True,
        "original_dataset": True,
        "year": 2026,
        "n_images": 402750,
        "n_images_identified": 402750,
        "n_individuals": 182,
        "wild": True,
        "clear_photos": False,
        "pose": "multiple",
        "unique_pattern": False,
        "from_video": True,
        "cropped": True,
        "span": "3 years",
        "size": 19964,
        "description": "The CHIRP video Re-ID dataset is part of a larger dataset covering a range of computer vision tasks, including object detection, keypoint estimation and action recognition of a wild population of Siberian Jays (*Perisoreus infaustus*) in Swedish Laplands. The video Re-ID dataset contains 16,109 samples across 183 unique individuals, on average 89 samples per individuals spanning multiple years. Each sample consists of 25 frames (1 second) for video re-id. All birds in the dataset are fitted with a unique combination of 3-4 colour rings on their legs, which can aid individual identification.",
        "processing": "Manual download",
    }
    outdated_dataset = False
    url = "https://edmond.mpg.de/api/access/datafile/345079"
    archive = "ReID.zip"

    @classmethod
    def _download(cls) -> None:
        exception_text = """Dataset must be downloaded manually.
            Check https://wildlifedatasets.github.io/wildlife-datasets/download_notes#chirp"""
        raise RuntimeError(exception_text)

    @staticmethod
    def _load_keypoints(root: str, img_paths: pd.Series) -> pd.Series:
        """Loads per-frame model-predicted keypoints from the `keypoints.csv` sidecar files.

        Each `data/{bird_id}/{video_territory}/` directory contains a `keypoints.csv` with
        one row per (image, keypoint) pair (columns `img`, `Keypoint`, `x`, `y`, `conf`).
        These are aggregated into a single dict per image, keyed by `img_paths`.
        """

        keypoints_files = glob.glob(os.path.join(root, "ReID", "data", "*", "*", "keypoints.csv"))
        if not keypoints_files:
            return pd.Series(np.nan, index=img_paths.index)

        long_df = pd.concat(
            (pd.read_csv(file, usecols=["img", "Keypoint", "x", "y", "conf"]) for file in keypoints_files),
            ignore_index=True,
        )

        def build_entry(group: pd.DataFrame) -> dict:
            return {row.Keypoint: (row.x, row.y, row.conf) for row in group.itertuples()}

        per_image = long_df.groupby("img")[["Keypoint", "x", "y", "conf"]].apply(build_entry)
        return img_paths.map(per_image)

    @staticmethod
    def _load_segmentation(root: str, img_paths: pd.Series, image_size: tuple[int, int] = (480, 480)) -> pd.Series:
        """Loads bird segmentation masks from the `masks.csv` sidecar files.

        Each `data/{bird_id}/{video_territory}/` directory contains a `masks.csv` with one row per
        image (columns `img`, `mask`). The mask is a list with one instance consisting of several
        polygons. These are converted to the COCO RLE format to save memory.
        """

        masks_files = glob.glob(os.path.join(root, "ReID", "data", "*", "*", "masks.csv"))
        if not masks_files:
            return pd.Series(np.nan, index=img_paths.index)

        h, w = image_size

        def to_rle(mask: str) -> dict:
            polygons = [polygon for instance in json.loads(mask) for polygon in instance]
            rle = mask_coco.merge(mask_coco.frPyObjects(polygons, h, w))
            return {"size": rle["size"], "counts": rle["counts"].decode("ascii")}

        per_image = {}
        for file in utils.ProgressBar(masks_files, desc="CHIRP masks", mininterval=1, ncols=100):
            masks = pd.read_csv(file, usecols=["img", "mask"])
            per_image.update(zip(masks["img"], masks["mask"].apply(to_rle)))
        return img_paths.map(per_image)

    def create_catalogue(self, load_keypoints: bool = False, load_segmentation: bool = True) -> pd.DataFrame:
        """Creates catalogue for CHIRP dataset.

        Args:
            load_keypoints (bool, optional): Whether to load the per-frame model-predicted
                keypoints (13-point bird pose) into a `keypoints` column. Scans all
                `keypoints.csv` sidecar files under `ReID/data/`, which is slow, so it is
                opt-in.
            load_segmentation (bool, optional): Whether to load the bird segmentation masks
                into a `segmentation` column (COCO RLE format). Scans all `masks.csv` sidecar
                files under `ReID/data/`, which takes about a minute.

        Returns:
            pd.DataFrame: A dataframe containing one row per image.
            The dataframe includes columns:

                - image_id (int): Unique identifier of the image.
                - identity (str): Individual bird identity label.
                - path (str): Relative path to the image file.
                - date (str): Recording date.
                - segmentation (dict): Bird segmentation mask in COCO RLE format (only if `load_segmentation=True`).
                - keypoints (dict[str, tuple[float, float, float]]): Mapping from keypoint name to its (x, y, confidence) (only if `load_keypoints=True`).
                - video (str): Identifier of the source video.
                - frame_number (int): Frame number within the video.
                - encounter_id (str): Identifier of the tracklet the image belongs to.
                - location (str): Territory where the video was recorded.
                - split_closed_set (str): Closed-set split (Train or Test).
                - split_disjointed_set (str): Disjointed-set split (Train, Query or Gallery).
                - split_open_set (str): Open-set split (Known_Train, Known_Test or Unknown_Test).
                - possible_territory (str): Birds possibly present in the territory of the video.
                - possible_neighbour (str): Birds possibly present among neighbouring territories.
        """

        root = self.get_root()
        possible_neighbour = pd.read_csv(os.path.join(root, "ReID", "PossibleBirds_Neighbours.csv"))
        possible_territory = pd.read_csv(os.path.join(root, "ReID", "PossibleBirds_Territory.csv"))

        data = pd.read_csv(os.path.join(root, "ReID", "Annotation.csv"))
        df = pd.DataFrame(
            {
                "image_id": data.index,
                "identity": data["id"].astype(str),
                "path": "ReID" + os.path.sep + data["img"].astype(str).str.replace("/", os.path.sep, regex=False),
                "date": data["Date"],
                "video": data["Video"],
                "frame_number": data["img"].str.extract(r"_F-(\d+)_")[0].astype(int),
                "encounter_id": data["UnqTrack"],
                "location": data["Territory"],
                "split_closed_set": data["ClosedSetSplit"],
                "split_disjointed_set": data["DisjointedSetSplit"],
                "split_open_set": data["OpenSetSplit"],
                "possible_territory": data["Video"].map(possible_territory.set_index("Video")["PossibleBirds"]),
                "possible_neighbour": data["Video"].map(possible_neighbour.set_index("Video")["PossibleBirds"]),
            }
        )
        if load_keypoints:
            df["keypoints"] = self._load_keypoints(root, data["img"].astype(str))
        if load_segmentation:
            df["segmentation"] = self._load_segmentation(root, data["img"].astype(str))
        return self.finalize_catalogue(df)
