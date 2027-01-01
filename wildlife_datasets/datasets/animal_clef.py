import json
import os
import re

import numpy as np
import pandas as pd

from .core.downloads import DownloadKaggle, DownloadURL
from .core.wildlife_dataset import WildlifeDataset, utils


class AnimalCLEF2026(DownloadKaggle, WildlifeDataset):
    summary = {
        "licenses": "Other",
        "licenses_url": "https://www.kaggle.com/competitions/animal-clef-2026",
        "url": "https://www.kaggle.com/competitions/animal-clef-2026",
        "publication_url": None,
        "cite": "",
        "animals": {"loggerhead turtle", "salamander", "lynx", "lizards"},
        "animals_simple": "multiple",
        "real_animals": True,
        "original_dataset": False,
        "year": 2026,
        "n_images": 15483,
        "n_images_identified": 15483,
        "n_individuals": 1450,
        "wild": True,
        "clear_photos": True,
        "pose": "multiple",
        "unique_pattern": True,
        "from_video": False,
        "cropped": True,
        "span": "very long",
        "size": 2080,
        "description": "AnimalCLEF2026 is a continuation of the AnimalCLEF2025 competition with a clustering task and an enhanced dataset.",
        "processing": "Kaggle required",
    }
    kaggle_url = "animal-clef-2026"
    kaggle_type = "competitions"

    def create_catalogue(self) -> pd.DataFrame:
        """
        Create the catalogue DataFrame for the AnimalCLEF2026 dataset.

        Returns:
            pd.DataFrame: A dataframe containing one row per image.
            The dataframe includes columns:

                - image_id (int): Unique identifier of the image.
                - identity (str): Individual identity label prefixed by the dataset name.
                - path (str): Relative path to the image file.
                - date (str): Capture date.
                - orientation (str): Viewpoint of the animal.
                - species (str): Species of the animal.
                - split (str): Competition split (train or test).
                - dataset (str): Name of the source dataset.
        """
        root = self.get_root()
        metadata = pd.read_csv(os.path.join(root, "metadata.csv"))
        return self.finalize_catalogue(metadata)


class AnimalCLEF2026_TexasHornedLizards(DownloadURL, WildlifeDataset):
    download_mode = None
    url = "https://repository.tcu.edu/bitstreams/f30a1884-8958-4da2-80c6-d3405819b751/download"
    archive = "7. THL images - Original.zip"

    def create_catalogue(self):
        root = self.get_root()
        data = utils.find_images(root)

        file_name = os.path.join(root, "individuals.csv")
        if os.path.exists(file_name):
            individuals = pd.read_csv(file_name)
            individuals = individuals.replace(r"\s+", "", regex=True)
        else:
            individuals = None

        path = data["path"] + os.path.sep + data["file"]
        date = [utils.get_image_date(os.path.join(root, p), shorten=False) for p in path]

        df = pd.DataFrame(
            {
                "image_id": range(len(data)),
                "path": path,
                "date": date,
                "identity": data["file"].apply(lambda x: find_individual(x, individuals=individuals)),
            }
        )
        return self.finalize_catalogue(df)


def find_individual(x, individuals=None):
    if individuals is None:
        return "unknown"

    x = re.sub(r"\s+", "", x)
    matches = individuals.isin([x])
    row_idx = matches.any(axis=1)
    row_idx = np.where(row_idx)[0]

    if len(row_idx) != 1:
        return "unknown"

    return str(row_idx[0])


class AnimalCLEF2025(DownloadKaggle, WildlifeDataset):
    summary = {
        "licenses": "Other",
        "licenses_url": "https://www.kaggle.com/competitions/animal-clef-2025",
        "url": "https://www.kaggle.com/competitions/animal-clef-2025",
        "publication_url": "https://ceur-ws.org/Vol-4038/paper_231.pdf",
        "cite": "adam2025overview",
        "animals": {"loggerhead turtle", "salamander", "lynx"},
        "animals_simple": "multiple",
        "real_animals": True,
        "original_dataset": False,
        "year": 2025,
        "n_images": 15209,
        "n_images_identified": 15209,
        "n_individuals": 1233,
        "wild": True,
        "clear_photos": True,
        "pose": "multiple",
        "unique_pattern": True,
        "from_video": False,
        "cropped": True,
        "span": "very long",
        "size": 1930,
        "description": "AnamalCLEF2025 was designed as a re-identification competition attracting over 200 participants. For testing, the authors have curated a dataset consisting of never-seen data of three species: (i)🐢 loggerhead sea turtles (Zakynthos, Greece), (ii) 🦎 salamanders (Czech Republic), and (iii) 🐆 Eurasian lynxes (Czech Republic).",
        "processing": "Kaggle required",
    }
    kaggle_url = "animal-clef-2025"
    kaggle_type = "competitions"

    def create_catalogue(self) -> pd.DataFrame:
        root = self.get_root()
        metadata = pd.read_csv(os.path.join(root, "metadata.csv"))
        return self.finalize_catalogue(metadata)


class AnimalCLEF2025_LynxID2025(WildlifeDataset):
    @classmethod
    def _download(cls):
        raise RuntimeError("This dataset is currently available only as part of the AnimalCLEF2025 competition.")

    @classmethod
    def _extract(cls):
        pass

    def create_catalogue(self) -> pd.DataFrame:
        root = self.get_root()
        data1 = pd.read_csv(os.path.join(root, "metadata_database.csv"))
        data2 = pd.read_csv(os.path.join(root, "metadata_query.csv"))
        data = pd.concat((data1, data2))
        data["path"] = data["path"].str[65:]
        data["species"] = "lynx"
        data["date"] = np.nan
        return self.finalize_catalogue(data)


class AnimalCLEF2025_SalamanderID2025(WildlifeDataset):
    @classmethod
    def _download(cls):
        raise RuntimeError("This dataset is currently available only as part of the AnimalCLEF2025 competition.")

    @classmethod
    def _extract(cls):
        pass

    def create_catalogue(self) -> pd.DataFrame:
        root = self.get_root()
        path_json = os.path.join("annotations", "instances_default.json")

        # Load annotations JSON file
        with open(os.path.join(root, path_json)) as file:
            data = json.load(file)

        # Check whether segmentation is different from a box
        for ann in data["annotations"]:
            if len(ann["bbox"]) != 4:
                raise ValueError("Bounding box missing")
            if ann["attributes"]["rotation"] not in [0, 359.99999999929037]:
                raise ValueError("Rotation is not 0")

        # Extract the data from the JSON file
        def create_dict1(i):
            return {
                "bbox": i["bbox"],
                "image_id": i["image_id"],
                "orientation": i["attributes"]["orientation"],
            }

        df_annotation = pd.DataFrame([create_dict1(i) for i in data["annotations"]])

        def create_dict2(i):
            return {"path": i["file_name"], "image_id": i["id"]}

        df_images = pd.DataFrame([create_dict2(i) for i in data["images"]])

        # Merge the information from the JSON file
        df = pd.merge(df_annotation, df_images, how="left", on="image_id")

        # Include identities
        df["filename"] = df["path"].apply(lambda x: x.split("/")[-1])
        identity = pd.read_csv(os.path.join(root, "metadata.csv"))
        identity = identity[["ts", "filename", "identity"]]
        n_before = len(df)
        df = pd.merge(df, identity, on="filename", validate="many_to_one")
        if len(df) != n_before:
            raise ValueError(f"The number of annotations changed from {n_before} to {len(df)} when adding identities.")
        df = df.drop("filename", axis=1)

        # There are 48 images with two bounding boxes which are actually the same.
        idx = []
        for _, df_file in df.groupby("path"):
            idx.append(df_file.index[0])
        df = df.loc[idx]

        # Finalize the dataframe
        df["path"] = df["path"].apply(lambda x: "images/" + x.split("/")[-1])
        df = df.rename({"ts": "date"}, axis=1)
        df["date"] = df["date"].str[:10]
        return self.finalize_catalogue(df)


class AnimalCLEF2025_SeaTurtleID2022(WildlifeDataset):
    @classmethod
    def _download(cls):
        raise RuntimeError("This dataset is currently available only as part of the AnimalCLEF2025 competition.")

    @classmethod
    def _extract(cls):
        pass

    def create_catalogue(self) -> pd.DataFrame:
        root = self.get_root()
        data = pd.read_csv(os.path.join(root, "annotations.csv"))
        data["image_name"] = data["path"].apply(lambda x: x.split("/")[-1])
        bbox = pd.read_csv(os.path.join(root, "bbox.csv"))
        data = utils.merge_one_to_one(data, bbox, on="image_name")

        df = pd.DataFrame(
            {
                "image_id": range(len(data)),
                "path": data["path"],
                "identity": data["identity"],
                "date": data["date"],
                "bbox": data[["bbox_x", "bbox_y", "bbox_width", "bbox_height"]].values.tolist(),
            }
        )
        return self.finalize_catalogue(df)
