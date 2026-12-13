import glob
import os

import numpy as np
import pandas as pd

from . import utils
from .datasets import WildlifeDataset
from .downloads import DownloadURL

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
    "reported_n_total": 402750,
    "reported_n_individuals": 182,
    "wild": True,
    "clear_photos": False,
    "pose": "multiple",
    "unique_pattern": False,
    "from_video": True,
    "cropped": True,
    "span": "3 years",
    "size": 19964,
    "description": "The CHIRP video Re-ID dataset is part of a larger dataset covering a range of computer vision tasks, including object detection, keypoint estimation and action recognition of a wild population of Siberian Jays (*Perisoreus infaustus*) in Swedish Laplands. The video Re-ID dataset contains 16,109 samples across 183 unique individuals, on average 89 samples per individuals spanning multiple years. Each sample consists of 25 frames (1 second) for video re-id. All birds in the dataset are fitted with a unique combination of 3-4 colour rings on their legs, which can aid individual identification.",
}


class CHIRP(DownloadURL, WildlifeDataset):
    summary = summary
    outdated_dataset = False
    url = "https://edmond.mpg.de/api/access/datafile/345079"
    archive = "ReID.zip"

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

    def create_catalogue(self, load_keypoints: bool = False) -> pd.DataFrame:
        """Creates catalogue for CHIRP dataset.

        Args:
            load_keypoints (bool, optional): Whether to load the per-frame model-predicted
                keypoints (13-point bird pose) into a `keypoints` column. Scans all
                `keypoints.csv` sidecar files under `ReID/data/`, which is slow, so it is
                opt-in.
        """

        root = self.get_root()
        possible_neighbour = pd.read_csv(os.path.join(root, "ReID", "PossibleBirds_Neighbours.csv"))
        possible_territory = pd.read_csv(os.path.join(root, "ReID", "PossibleBirds_Territory.csv"))

        data = pd.read_csv(os.path.join(root, "ReID", "Annotation.csv"))
        df = pd.DataFrame(
            {
                "image_id": data.index,
                "identity": data["id"].astype(str),
                "path": "ReID/" + os.path.sep + data["img"].astype(str).str.replace("/", os.path.sep, regex=False),
                "date": data["Date"],
                "video_name": data["Video"],
                "observation_id": data["UnqTrack"].map(
                    {track: idx for idx, track in enumerate(data["UnqTrack"].unique())}
                ),
                "observation_name": data["UnqTrack"],
                "territory": data["Territory"],
                "year": data["Year"],
                "split-closed_set": data["ClosedSetSplit"],
                "split-disjointed_set": data["DisjointedSetSplit"],
                "split-open_set": data["OpenSetSplit"],
                "possible_territory": data["Video"].map(possible_territory.set_index("Video")["PossibleBirds"]),
                "possible_neighbour": data["Video"].map(possible_neighbour.set_index("Video")["PossibleBirds"]),
            }
        )
        if load_keypoints:
            df["keypoints"] = self._load_keypoints(root, data["img"].astype(str))
        return self.finalize_catalogue(df)
