import json
import os
import string

import numpy as np
import pandas as pd

from .core import utils
from .core.wildlife_dataset import WildlifeDataset


class IPanda50(WildlifeDataset):
    download_mode = "auto"
    summary = {
        "licenses": None,
        "licenses_url": None,
        "url": "https://github.com/iPandaDateset/iPanda-50",
        "publication_url": "https://ieeexplore.ieee.org/abstract/document/9347819",
        "cite": "wang2021giant",
        "animals": {"great panda"},
        "animals_simple": "pandas",
        "real_animals": True,
        "original_dataset": True,
        "year": 2021,
        "n_images": 6874,
        "n_images_identified": 6874,
        "n_individuals": 50,
        "wild": False,
        "clear_photos": True,
        "pose": "multiple",
        "unique_pattern": True,
        "from_video": False,
        "cropped": True,
        "span": "unknown",
        "size": 929,
        "description": "The authors collected giant panda streaming videos from the Panda Channel, which contains daily routine videos of pandas at different ages. The identity annotations are provided by professional zookeepers and breeders. The authors manually selected images with various illuminations, viewpoints, postures, and occlusions. In addition, they manually cropped out each individual panda with a tight bounding box and provided additional eye annotations.",
        "modifications": "Few image renamed",
    }
    masks_url = "imageomics/cfr-wildlife-masks/data/IPanda50"
    downloads = [
        ("https://drive.google.com/uc?id=1nkh-g6a8JvWy-XsMaZqrN2AXoPlaXuFg", "iPanda50-images.zip"),
        ("https://drive.google.com/uc?id=1gVREtFWkNec4xwqOyKkpuIQIyWU_Y_Ob", "iPanda50-split.zip"),
        ("https://drive.google.com/uc?id=1jdACN98uOxedZDT-6X3rpbooLAAUEbNY", "iPanda50-eyes-labels.zip"),
    ]

    @classmethod
    def _download(cls):
        exception_text = """Download failed. GDown quota probably reached. Download dataset manually.
            Check https://wildlifedatasets.github.io/wildlife-datasets/preprocessing#ipanda50"""
        for url, archive in cls.downloads:
            utils.gdown_download(url, archive, exception_text=exception_text)

    @classmethod
    def _extract(cls):
        for url, archive in cls.downloads:
            utils.extract_archive(archive, delete=True)

    def create_catalogue(self) -> pd.DataFrame:
        """
        Create the catalogue DataFrame for the IPanda50 dataset.

        Returns:
            pd.DataFrame: A dataframe containing one row per image.
            The dataframe includes columns:

                - image_id (str): Unique image identifier.
                - identity (str): Individual identity label.
                - path (str): Relative path to the image file.
                - video (str): Identifier of the video, missing if not in the file name.
                - frame_number (int): Frame number within the video, missing if not in the file name.
                - encounter_id (int): Identifier of the individual within the video, missing if the video is missing.
                - keypoints (dict[str, tuple[float, float]]): Mapping from keypoint name (two points per eye, e.g. left_eye_1, left_eye_2) to its (x, y) coordinates. NaN when eye labels are missing.
        """
        root = self.get_root()

        # Remove non-ASCII characters from image names while keeping backwards compatibility
        file_name = os.path.join(root, "changes.csv")
        if not os.path.exists(file_name):
            data = utils.find_images(root)
            ids_old = []
            ids_new = []
            paths_new = []
            for path in data["path"] + os.path.sep + data["file"]:
                path_new = "".join(c for c in path if c in string.printable)
                paths_new.append(path_new)
                # Check if there are non-ASCII characters
                if path_new != path:
                    os.rename(os.path.join(root, path), os.path.join(root, path_new))
                    # Save changes in image_id
                    ids_old.append(utils.create_id(pd.Series(os.path.split(path)[-1])).iloc[0])
                    ids_new.append(utils.create_id(pd.Series(os.path.split(path_new)[-1])).iloc[0])
            if len(paths_new) != len(set(paths_new)):
                raise ValueError("Non-unique names. Something went wrong when renaming.")
            pd.DataFrame({"id_old": ids_old, "id_new": ids_new}).to_csv(file_name)

        # Remove non-ASCII characters from keypoint files to match the image names
        for path, _, files in os.walk(os.path.join(root, "iPanda50-eyes-labels")):
            for file in files:
                file_new = "".join(c for c in file if c in string.printable)
                if file_new != file:
                    os.rename(os.path.join(path, file), os.path.join(path, file_new))

        # Find all images in root
        data = utils.find_images(root)
        folders = data["path"].str.split(os.path.sep, expand=True)

        # Extract keypoint information about eyes
        keypoints = []
        for path in data["path"] + os.path.sep + data["file"]:
            path_split = os.path.normpath(path).split(os.path.sep)
            path_json = os.path.join(
                "iPanda50-eyes-labels", path_split[1], os.path.splitext(path_split[2])[0] + ".json"
            )
            keypoints_entry = {}
            if os.path.exists(os.path.join(root, path_json)):
                with open(os.path.join(root, path_json)) as file:
                    keypoints_file = json.load(file)["shapes"]
                for shape in keypoints_file:
                    for i, point in enumerate(np.reshape(shape["points"], (2, 2)), start=1):
                        keypoints_entry[f"{shape['label']}_{i}"] = tuple(point)
            keypoints.append(keypoints_entry or np.nan)

        # Finalize the dataframe
        df = pd.DataFrame(
            {
                "image_id": utils.create_id(data["file"]),
                "path": data["path"] + os.path.sep + data["file"],
                "identity": folders[1],
                "keypoints": keypoints,
            }
        )

        # Change image_id of renamed files to keep backward compability
        df_changes = pd.read_csv(file_name)
        id_changes = {}
        for _, df_row in df_changes.iterrows():
            id_changes[df_row["id_new"]] = df_row["id_old"]
        df = df.replace(id_changes)

        # Extract video and frame from file names such as 30_v009_f000055.jpg, some files do not contain them
        file_info = data["file"].str.extract(r"^(\d+_v\d+)_f(\d+)")
        df["video"] = file_info[0]
        df["frame_number"] = file_info[1].astype("Int64")
        df["encounter_id"] = utils.get_encounter_id(df["identity"], df["video"], self.unknown_name)

        # Finalize the dataframe
        return self.finalize_catalogue(df)
