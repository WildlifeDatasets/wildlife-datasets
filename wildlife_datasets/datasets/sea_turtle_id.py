import json
import os

import numpy as np
import pandas as pd

from .core import utils
from .core.downloads import DownloadKaggle
from .core.utils import parse_bbox_mask
from .core.wildlife_dataset import WildlifeDataset


class SeaTurtleID2022(DownloadKaggle, WildlifeDataset):
    summary = {
        "licenses": "Other",
        "licenses_url": "https://www.kaggle.com/datasets/wildlifedatasets/seaturtleid2022",
        "url": "https://www.kaggle.com/datasets/wildlifedatasets/seaturtleid2022",
        "publication_url": "https://openaccess.thecvf.com/content/WACV2024/html/Adam_SeaTurtleID2022_A_Long-Span_Dataset_for_Reliable_Sea_Turtle_Re-Identification_WACV_2024_paper.html",
        "cite": "adam2024seaturtleid2022",
        "animals": {"loggerhead turtle"},
        "animals_simple": "sea turtles",
        "real_animals": True,
        "original_dataset": True,
        "year": 2022,
        "n_images": 8729,
        "n_images_identified": 8729,
        "n_individuals": 438,
        "wild": True,
        "clear_photos": False,
        "pose": "multiple",
        "unique_pattern": True,
        "from_video": False,
        "cropped": False,
        "span": "12 years",
        "size": 2000,
        "description": "SeaTurtleID is a novel large-scale dataset of Mediterranean loggerhead sea turtles. These turtles are well-suited to photo-identification due to their unique scale patterns, which can be used to identify individual turtles and remain stable throughout their lives. These patterns are found on the lateral and dorsal sides of the turtle's head and differ between the left and right sides of the same turtle.\n\nThe dataset contains photographs continuously captured over 12 years, from 2010 to 2021. With 7774 photographs and 400 individuals, the dataset represents the most extensive publicly available dataset for sea turtle identification in the wild. The images are uncropped, with various backgrounds and each have time stamp of capture. Approximately 90% of photographs have size 5472×3648 pixels, the average photograph size is 5289×3546 pixels, while the head occupies on average 639×551 pixels. The photographs were captured using three different cameras with various accessories and taken from various distances at depths ranging from 1 to 8 meters, with most taken at less than 5 meters deep.\n\nThe annotation of individual identities for the SeaTurtleID dataset was done manually by an experienced curator and validated by automatic reidentification methods. Head segmentation masks and corresponding bounding boxes were generated using a combination of manual and machine annotation.",
        "processing": "Kaggle required",
    }
    kaggle_url = "wildlifedatasets/seaturtleid2022"
    kaggle_type = "datasets"

    def create_catalogue(self, category_name="head") -> pd.DataFrame:
        """Creates dataframe for SeaTurtleID2022.

        Args:
            category_name (str, optional): Choose one from ['turtle', 'flipper', 'head'].

        Returns:
            pd.DataFrame: A dataframe containing one row per annotation of `category_name`
            (images without such annotation are kept with missing bbox).
            The dataframe includes columns:

                - image_id (int): Unique row identifier.
                - identity (str): Individual identity label.
                - path (str): Relative path to the image file.
                - bbox (list[float]): Bounding box of the selected category.
                - date (str): Capture date and time.
                - encounter_id (int): Identifier of the encounter (images of one individual without a break over 30 minutes, or from one day if the time is unknown).
                - orientation (str): Orientation of the head or turtle (left, right, top, topleft, topright, front or below); location of the flipper for `category_name="flipper"`.
                - segmentation (dict): Segmentation mask in the RLE format.
                - split (str): Closed-set split (train, valid or test).
                - split_closed_random (str): Random closed-set split (train, valid or test).
                - split_open (str): Open-set split (train, valid or test).
                - image_quality (int): Clarity of the image (1 = best, 4 = worst).
        """

        root = self.get_root()
        # Load annotations JSON file
        path_json = os.path.join("turtles-data", "data", "annotations.json")
        with open(os.path.join(root, path_json)) as file:
            data = json.load(file)
        path_csv = os.path.join("turtles-data", "data", "metadata_splits.csv")
        with open(os.path.join(root, path_csv)) as file:
            df_images = pd.read_csv(file)
        # Extract categories
        categories = {}
        for category in data["categories"]:
            categories[category["name"]] = category["id"]
        if category_name == "flipper":
            orientation_col = "location"
        else:
            orientation_col = "orientation"
        if category_name not in categories:
            raise ValueError(f"Category {category_name} not allowed. Choose one from {categories.keys()}.")
        category_id = categories[category_name]

        # Extract data from the JSON file
        def create_dict(i):
            return {
                "id": i["id"],
                "bbox": i["bbox"],
                "image_id": i["image_id"],
                "segmentation": i["segmentation"],
                "orientation": (i["attributes"][orientation_col] if orientation_col in i["attributes"] else np.nan),
            }

        df_annotation = pd.DataFrame([create_dict(i) for i in data["annotations"] if i["category_id"] == category_id])
        idx_bbox = ~df_annotation["bbox"].isnull()
        df_annotation.loc[idx_bbox, "bbox"] = df_annotation.loc[idx_bbox, "bbox"].apply(parse_bbox_mask)
        df_images = df_images.rename({"id": "image_id"}, axis=1)

        # Merge the information from the JSON file
        df = pd.merge(df_images, df_annotation, on="image_id", how="outer")
        df["path"] = "turtles-data" + os.path.sep + "data" + os.path.sep + df["file_name"].str.replace("/", os.path.sep)
        df = df.drop(["id", "file_name", "date", "width", "height", "year"], axis=1)
        df = df.rename({"split_closed": "split", "clarity": "image_quality", "timestamp": "date"}, axis=1)

        df["image_id"] = range(1, len(df) + 1)
        df["encounter_id"] = utils.get_encounter_id_from_date(
            df["identity"], df["date"], self.unknown_name, unknown_time="one_per_day"
        )
        return self.finalize_catalogue(df)


class SeaTurtleIDHeads(DownloadKaggle, WildlifeDataset):
    summary = {
        "licenses": "Other",
        "licenses_url": "https://www.kaggle.com/datasets/wildlifedatasets/seaturtleidheads",
        "url": "https://www.kaggle.com/datasets/wildlifedatasets/seaturtleidheads",
        "publication_url": "https://openaccess.thecvf.com/content/WACV2024/html/Adam_SeaTurtleID2022_A_Long-Span_Dataset_for_Reliable_Sea_Turtle_Re-Identification_WACV_2024_paper.html",
        "cite": "adam2024seaturtleid2022",
        "animals": {"loggerhead turtle"},
        "animals_simple": "sea turtles",
        "real_animals": True,
        "original_dataset": True,
        "year": 2022,
        "n_images": 7582,
        "n_images_identified": 7582,
        "n_individuals": 400,
        "wild": True,
        "clear_photos": False,
        "pose": "multiple",
        "unique_pattern": True,
        "from_video": False,
        "cropped": True,
        "span": "11.2 years",
        "size": 425,
    }
    kaggle_url = "wildlifedatasets/seaturtleidheads"
    kaggle_type = "datasets"

    def create_catalogue(self) -> pd.DataFrame:
        """
        Create the catalogue DataFrame for the SeaTurtleIDHeads dataset.

        Returns:
            pd.DataFrame: A dataframe containing one row per image.
            The dataframe includes columns:

                - image_id (int): Unique image identifier.
                - identity (str): Individual identity label.
                - path (str): Relative path to the image file.
                - date (str): Capture date and time.
                - encounter_id (int): Identifier of the encounter (images of one individual without a break over 30 minutes, or from one day if the time is unknown).
                - orientation (str): Position of the head (left, right, top, topleft, topright, front or below).
        """
        root = self.get_root()
        # Load annotations JSON file
        path_json = "annotations.json"
        with open(os.path.join(root, path_json)) as file:
            data = json.load(file)

        # Extract dtaa from the JSON file
        def create_dict1(i):
            return {
                "id": i["id"],
                "image_id": i["image_id"],
                "identity": i["identity"],
                "orientation": i["position"],
            }

        df_annotation = pd.DataFrame([create_dict1(i) for i in data["annotations"]])

        def create_dict2(i):
            return {
                "file_name": i["path"].split("/")[-1],
                "image_id": i["id"],
                "date": i["date"],
            }

        df_images = pd.DataFrame([create_dict2(i) for i in data["images"]])

        # Merge the information from the JSON file
        df = utils.merge_one_to_one(df_annotation, df_images, on="image_id")
        df["path"] = "images" + os.path.sep + df["identity"] + os.path.sep + df["file_name"]
        df = df.drop(["image_id", "file_name"], axis=1)
        # Some images have only the day, their time is set to 00:00:00
        only_day = df["date"].str.len() == 10
        df.loc[only_day, "date"] = df.loc[only_day, "date"] + " 00:00:00"
        date = pd.to_datetime(df["date"], format="%Y:%m:%d %H:%M:%S")
        df["date"] = date.dt.strftime("%Y-%m-%d %H:%M:%S")

        # Finalize the dataframe
        df = df.rename({"id": "image_id"}, axis=1)
        df["encounter_id"] = utils.get_encounter_id_from_date(
            df["identity"], df["date"], self.unknown_name, unknown_time="one_per_day"
        )
        return self.finalize_catalogue(df)
