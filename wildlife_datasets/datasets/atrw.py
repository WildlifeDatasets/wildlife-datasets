import json
import os

import pandas as pd

from . import utils
from .datasets import WildlifeDataset

summary = {
    "licenses": "Attribution-NonCommercial-ShareAlike 4.0 International",
    "licenses_url": "https://creativecommons.org/licenses/by-nc-sa/4.0/",
    "url": "https://lila.science/datasets/atrw",
    "publication_url": "https://arxiv.org/abs/1906.05586",
    "cite": "li2019atrw",
    "animals": {"amur tiger"},
    "animals_simple": "tigers",
    "real_animals": True,
    "original_dataset": True,
    "year": 2019,
    "n_images": 5415,
    "n_images_identified": 5415,
    "n_individuals": 182,
    "wild": False,
    "clear_photos": False,
    "pose": "double",
    "unique_pattern": True,
    "from_video": True,
    "cropped": False,
    "span": "short",
    "size": 1760,
    "description": "The ATRW (Amur Tiger Re-identification in the Wild) dataset was collected with the help of WWF in ten zoos in China. The images were extracted from videos. Besides tiger re-identification, the dataset can also be used for tiger detection and pose estimation.",
}

summary_v2 = {
    **summary,
    "n_images": 3651,
    "n_images_identified": 3651,
    "modifications": "Duplicated test crops removed; their keypoints moved to the full images",
}


def _shift_keypoints(
    keypoints: dict[str, tuple[float, float]] | None, bbox: list[float]
) -> dict[str, tuple[float, float]] | None:
    if utils.is_na(keypoints):
        return None
    return {name: (x + bbox[0], y + bbox[1]) for name, (x, y) in keypoints.items()}


class ATRW(WildlifeDataset):
    outdated_dataset = True
    download_mode = "auto"
    summary = summary
    masks_url = "imageomics/cfr-wildlife-masks/data/ATRW"
    url = "https://github.com/cvwc2019/ATRWEvalScript/archive/refs/heads/main.zip"
    archive = "main.zip"
    keypoint_names = (
        "left_ear",
        "right_ear",
        "nose",
        "right_shoulder",
        "right_front_paw",
        "left_shoulder",
        "left_front_paw",
        "right_hip",
        "right_knee",
        "right_back_paw",
        "left_hip",
        "left_knee",
        "left_back_paw",
        "tail",
        "center",
    )
    downloads = [
        # Wild dataset (Detection)
        (
            "https://lilawildlife.blob.core.windows.net/lila-wildlife/cvwc2019/test/atrw_detection_test.tar.gz",
            "atrw_detection_test.tar.gz",
        ),
        # Re-ID dataset
        (
            "https://lilawildlife.blob.core.windows.net/lila-wildlife/cvwc2019/train/atrw_reid_train.tar.gz",
            "atrw_reid_train.tar.gz",
        ),
        (
            "https://lilawildlife.blob.core.windows.net/lila-wildlife/cvwc2019/train/atrw_anno_reid_train.tar.gz",
            "atrw_anno_reid_train.tar.gz",
        ),
        (
            "https://lilawildlife.blob.core.windows.net/lila-wildlife/cvwc2019/test/atrw_reid_test.tar.gz",
            "atrw_reid_test.tar.gz",
        ),
        (
            "https://lilawildlife.blob.core.windows.net/lila-wildlife/cvwc2019/test/atrw_anno_reid_test.tar.gz",
            "atrw_anno_reid_test.tar.gz",
        ),
    ]

    @classmethod
    def _download(cls):
        for url, archive in cls.downloads:
            utils.download_url(url, archive)
        # Evaluation scripts
        utils.download_url(cls.url, cls.archive)

    @classmethod
    def _extract(cls):
        for url, archive in cls.downloads:
            archive_name = archive.split(".")[0]
            utils.extract_archive(archive, archive_name, delete=True)
        # Evaluation scripts
        utils.extract_archive(cls.archive, "eval_script", delete=True)

    def create_catalogue(self) -> pd.DataFrame:
        """
        Create the catalogue DataFrame for the ATRW dataset.

        Returns:
            pd.DataFrame: A dataframe containing one row per annotation (one tiger in an image).
            The dataframe includes columns:

                - image_id (str): Unique identifier of the annotation.
                - identity (int): Individual tiger identity label.
                - path (str): Relative path to the image file.
                - bbox (list[float]): Bounding box (only for the wild test images).
                - keypoints (dict[str, tuple[float, float]]): Mapping from keypoint name (left_ear, right_ear, nose, ..., tail, center) to its (x, y) coordinates.
                - split (str): Original split (train or test).
        """
        df_train = self._load_train()
        df_test1 = self._load_test_plain().drop("frame", axis=1)
        df_test2 = self._load_test_wild().drop("frame", axis=1)

        # Finalize the dataframe
        df = pd.concat([df_train, df_test1, df_test2])
        df["id"] = utils.create_id(df["id"].astype(str))
        df.rename({"id": "image_id"}, axis=1, inplace=True)
        return self.finalize_catalogue(df)

    def _load_train(self) -> pd.DataFrame:
        # Load information for the reid_train part of the dataset
        root = self.get_root()
        ids = pd.read_csv(
            os.path.join(root, "atrw_anno_reid_train", "reid_list_train.csv"),
            names=["identity", "path"],
            header=None,
        )
        ids["id"] = ids["path"].str.split(".", expand=True)[0].astype(int)
        ids["split"] = "train"

        # Load keypoints for the reid_train part of the dataset
        with open(os.path.join(root, "atrw_anno_reid_train", "reid_keypoints_train.json")) as file:
            keypoints = json.load(file)
        df_keypoints = {
            "path": pd.Series(keypoints.keys()),
            "keypoints": pd.Series(list(pd.DataFrame([keypoints[key] for key in keypoints.keys()]).to_numpy())),
        }
        data = pd.DataFrame(df_keypoints)
        data["keypoints"] = data["keypoints"].apply(
            lambda kp: utils.keypoints_to_dict(kp, self.keypoint_names, values_per_point=3)
        )

        # Merge information for the reid_train part of the dataset
        df_train = pd.merge(ids, data, on="path", how="left")
        df_train["path"] = "atrw_reid_train" + os.path.sep + "train" + os.path.sep + df_train["path"]
        return df_train

    def _load_test_plain(self) -> pd.DataFrame:
        # Load information for the test_plain part of the dataset
        root = self.get_root()
        with open(
            os.path.join(root, "eval_script", "ATRWEvalScript-main", "annotations", "gt_test_plain.json")
        ) as file:
            identity = json.load(file)
        identity = pd.DataFrame(identity)
        identity["frame"] = identity["frame"].apply(tuple)
        ids = pd.read_csv(os.path.join(root, "atrw_anno_reid_test", "reid_list_test.csv"), names=["path"], header=None)
        ids["id"] = ids["path"].str.split(".", expand=True)[0].astype(int)
        ids["split"] = "test"
        ids = pd.merge(ids, identity, left_on="id", right_on="imgid", how="left")
        ids = ids.drop(["query", "imgid"], axis=1)
        ids.rename(columns={"entityid": "identity"}, inplace=True)

        # Load keypoints for the test part of the dataset
        with open(os.path.join(root, "atrw_anno_reid_test", "reid_keypoints_test.json")) as file:
            keypoints = json.load(file)
        df_keypoints = {
            "path": pd.Series(keypoints.keys()),
            "keypoints": pd.Series(list(pd.DataFrame([keypoints[key] for key in keypoints.keys()]).to_numpy())),
        }
        data = pd.DataFrame(df_keypoints)
        data["keypoints"] = data["keypoints"].apply(
            lambda kp: utils.keypoints_to_dict(kp, self.keypoint_names, values_per_point=3)
        )

        # Merge information for the test_plain part of the dataset
        df_test1 = pd.merge(ids, data, on="path", how="left")
        df_test1["path"] = "atrw_reid_test" + os.path.sep + "test" + os.path.sep + df_test1["path"]
        return df_test1

    def _load_test_wild(self) -> pd.DataFrame:
        # Load information for the test_wild part of the dataset
        root = self.get_root()
        with open(os.path.join(root, "eval_script", "ATRWEvalScript-main", "annotations", "gt_test_wild.json")) as file:
            identity = json.load(file)
        ids = utils.find_images(os.path.join(root, "atrw_detection_test", "test"))
        ids["imgid"] = ids["file"].str.split(".", expand=True)[0].astype("int")
        entries = []
        for key in identity.keys():
            for entry in identity[key]:
                bbox = [
                    entry["bbox"][0],
                    entry["bbox"][1],
                    entry["bbox"][2] - entry["bbox"][0],
                    entry["bbox"][3] - entry["bbox"][1],
                ]
                entries.append(
                    {"imgid": int(key), "bbox": bbox, "identity": entry["eid"], "frame": tuple(entry["fid"])}
                )
        entries = pd.DataFrame(entries)

        # Merge information for the test_wild part of the dataset
        df_test2 = pd.merge(ids, entries, on="imgid", how="left")
        df_test2["path"] = "atrw_detection_test" + os.path.sep + "test" + os.path.sep + df_test2["file"]
        df_test2["id"] = df_test2["imgid"].astype(str) + "_" + df_test2["identity"].astype(str)
        df_test2["split"] = "test"
        df_test2 = df_test2.drop(["file", "imgid"], axis=1)
        return df_test2


class ATRWv2(ATRW):
    outdated_dataset = False
    summary = summary_v2

    def create_catalogue(self) -> pd.DataFrame:
        """
        Create the catalogue DataFrame for the ATRWv2 dataset.

        ATRW contains every test animal twice, as a crop and as a bounding box on the full frame.
        This version keeps only the full frames and adds the keypoints from the crops to them.

        Returns:
            pd.DataFrame: A dataframe containing one row per annotation (one tiger in an image).
            The dataframe includes columns:

                - image_id (str): Unique identifier of the annotation.
                - identity (int): Individual tiger identity label.
                - path (str): Relative path to the image file (crops for train, full frames for test).
                - bbox (list[float]): Bounding box (only for the test images).
                - keypoints (dict[str, tuple[float, float]]): Mapping from keypoint name (left_ear, right_ear, nose, ..., tail, center) to its (x, y) coordinates in the image.
                - split (str): Original split (train or test).
        """
        df_train = self._load_train()
        df_plain = self._load_test_plain()
        df_test = self._load_test_wild()

        # Add keypoints from the crops to the full frames
        df_test = pd.merge(
            df_test,
            df_plain[["identity", "frame", "keypoints"]],
            on=["identity", "frame"],
            how="left",
            validate="one_to_one",
        )
        df_test["keypoints"] = [
            _shift_keypoints(keypoints, bbox) for keypoints, bbox in zip(df_test["keypoints"], df_test["bbox"])
        ]
        df_test = df_test.drop("frame", axis=1)

        # Finalize the dataframe
        df = pd.concat([df_train, df_test])
        df["id"] = utils.create_id(df["id"].astype(str))
        df.rename({"id": "image_id"}, axis=1, inplace=True)
        return self.finalize_catalogue(df)
