import json
import os

import numpy as np
import pandas as pd

from . import utils
from .wildlife_dataset import WildlifeDataset


class WildlifeDatasetWildMe(WildlifeDataset):
    def create_catalogue_wildme(self, prefix: str, year: int) -> pd.DataFrame:
        """
        Create the catalogue DataFrame for WildMe datasets in the COCO format.

        Args:
            prefix (str): Prefix of the COCO folder (e.g. gzgc).
            year (int): Year in the names of the annotation file and image folder.

        Returns:
            pd.DataFrame: A dataframe containing one row per annotation
            (several rows per image when an image contains multiple animals).
            The dataframe includes columns:

                - image_id (int): Unique annotation identifier.
                - identity (str): Individual identity label.
                - path (str): Relative path to the image file.
                - bbox (list[int]): Bounding box in the [x, y, w, h] format.
                - date (str): Capture date and time. Dropped if missing for all images.
                - orientation (str): Viewpoint of the animal (e.g. left, frontright).
                - segmentation (list[float]): Segmentation polygon. NaN when it is equal to the bounding box. Dropped if missing for all annotations.
                - species (str): Species name.
        """
        root = self.get_root()
        # Get paths for annotation JSON file and for folder with images
        path_json = os.path.join(prefix + ".coco", "annotations", "instances_train" + str(year) + ".json")
        path_images = os.path.join(prefix + ".coco", "images", "train" + str(year))

        # Load annotations JSON file
        with open(os.path.join(root, path_json)) as file:
            data = json.load(file)

        # Check whether segmentation is different from a box
        for ann in data["annotations"]:
            if len(ann["segmentation"]) != 1:
                raise ValueError("Wrong number of segmentations")

        # Extract the data from the JSON file
        def create_dict1(i):
            return {
                "identity": i["name"],
                "bbox": utils.segmentation_bbox(i["segmentation"][0]),
                "image_id": i["image_id"],
                "category_id": i["category_id"],
                "segmentation": i["segmentation"][0],
                "orientation": i["viewpoint"],
            }

        df_annotation = pd.DataFrame([create_dict1(i) for i in data["annotations"]])

        def create_dict2(i):
            return {
                "file_name": i["file_name"],
                "image_id": i["id"],
                "date": i["date_captured"],
            }

        df_images = pd.DataFrame([create_dict2(i) for i in data["images"]])
        species = pd.DataFrame(data["categories"])
        species = species.rename(columns={"id": "category_id", "name": "species"})

        # Merge the information from the JSON file
        df = pd.merge(df_annotation, species, how="left", on="category_id")
        df = pd.merge(df, df_images, how="left", on="image_id")

        # Modify some columns
        df["path"] = path_images + os.path.sep + df["file_name"]
        df["id"] = range(len(df))
        df.loc[df["identity"] == "____", "identity"] = self.unknown_name

        # Remove segmentations which are the same as bounding boxes
        ii = []
        for i in range(len(df)):
            ii.append(utils.is_annotation_bbox(df.iloc[i]["segmentation"], df.iloc[i]["bbox"], tol=3))
        df.loc[ii, "segmentation"] = np.nan

        # Rename empty dates
        df.loc[df["date"] == "NA", "date"] = np.nan

        # Remove columns without any information
        df = df.drop([col for col in ["date", "segmentation"] if df[col].isnull().all()], axis=1)

        # Remove superficial columns
        df = df.drop(["image_id", "file_name", "supercategory", "category_id"], axis=1)
        df.rename({"id": "image_id"}, axis=1, inplace=True)
        return self.finalize_catalogue(df)
