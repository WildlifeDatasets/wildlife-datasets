import json
import os

import numpy as np
import pandas as pd

from .core import utils
from .core.downloads import DownloadURL
from .core.wildlife_dataset import WildlifeDataset

summary_common = {
    "licenses": "Community Data License Agreement – Permissive",
    "licenses_url": "https://cdla.dev/permissive-1-0/",
    "real_animals": True,
    "original_dataset": True,
    "wild": True,
}


class WildlifeDatasetWildMe(WildlifeDataset):
    unknown_time = "raise"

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
                - encounter_id (int): Identifier of the encounter (images of one individual without a break over 30 minutes).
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
        df = df.rename({"id": "image_id"}, axis=1)
        if "date" in df.columns:
            df["encounter_id"] = utils.get_encounter_id_from_date(
                df["identity"], df["date"], self.unknown_name, unknown_time=self.unknown_time
            )
        return self.finalize_catalogue(df)


class BelugaID(DownloadURL, WildlifeDatasetWildMe):
    unknown_time = "one_per_day"
    outdated_dataset = True
    summary = {
        **summary_common,
        "url": "https://lila.science/datasets/beluga-id-2022/",
        "publication_url": None,
        "cite": "belugaid",
        "animals": {"beluga whale"},
        "animals_simple": "whales",
        "year": 2022,
        "n_images": 9304,
        "n_images_identified": 8559,
        "n_individuals": 788,
        "clear_photos": True,
        "pose": "single",
        "unique_pattern": False,
        "from_video": False,
        "cropped": True,
        "span": "2.1 years",
        "size": 590,
        "description": "The high-quality datasets BelugaID, HyenaID2022 and LeopardID2022 were published by WildMe. They contain labelled images of beluga whales, heynas and leopards. BelugaID represents a collaborative effort based on the data collection and population modeling efforts conducted in the Cook Inlet off the cost of Alaska from 2016-2019. HyenaID2022 and LeopardID2022 represent a collaborative effort based on the data collection and population modeling efforts conducted by the Botswana Predator Conservation Trust. BelugaID contains pre-cropped high-quality images taken mostly from the top. On the other hand, HyenaID2022 and LeopardID2022 contain both day-time and night-time photos with largely various quality. In some photos, it is even difficult to spot the corresponding animal. The latter two datasets are annotated with viewpoints and bounding boxes.",
    }
    masks_url = "imageomics/cfr-wildlife-masks/data/BelugaID"
    downloads = [
        ("https://lilawildlife.blob.core.windows.net/lila-wildlife/wild-me/beluga.coco.tar.gz", "beluga.coco.tar.gz"),
        ("https://lilawildlife.blob.core.windows.net/lila-wildlife/wild-me/beluga-id-test.zip", "beluga-id-test.zip"),
    ]

    def create_catalogue(self) -> pd.DataFrame:
        """
        Create the catalogue DataFrame for the BelugaID dataset.

        Returns:
            pd.DataFrame: A dataframe containing one row per annotation.
            The dataframe includes columns:

                - image_id (int): Unique identifier of the annotation.
                - identity (str): Individual whale identity label.
                - path (str): Relative path to the image file.
                - bbox (list[int]): Bounding box.
                - date (str): Capture timestamp.
                - encounter_id (int): Identifier of the encounter (images of one individual without a break over 30 minutes, or from one day if the time is unknown).
                - orientation (str): Viewpoint of the animal.
                - species (str): Species of the animal.
        """
        return self.create_catalogue_wildme(os.path.join("beluga", "beluga"), 2022)


class BelugaIDv2(BelugaID):
    outdated_dataset = False

    def create_catalogue(self) -> pd.DataFrame:
        """
        Create the catalogue DataFrame for the BelugaIDv2 dataset.

        Returns:
            pd.DataFrame: A dataframe containing one row per annotation.
            The dataframe includes columns:

                - image_id (int): Unique identifier of the annotation.
                - identity (str): Individual whale identity label.
                - path (str): Relative path to the image file.
                - bbox (list[int]): Bounding box (only for the train part).
                - date (str): Capture timestamp.
                - encounter_id (int): Identifier of the encounter (images of one individual without a break over 30 minutes, or from one day if the time is unknown).
                - orientation (str): Viewpoint of the animal.
                - species (str): Species of the animal.
                - split (str): Split (train for original data, test for the new data).
        """
        root = self.get_root()
        # Use the original data
        df_train = self.create_catalogue_wildme(os.path.join("beluga", "beluga"), 2022)
        df_train["split"] = "train"

        # Get the conversion of identities between original and new data
        data_train = pd.read_csv(os.path.join(root, "beluga-id-test", "private_train_metadata.csv"))
        id_conversion = {}
        for old_id, data_train_red in data_train.groupby("original_whale_id"):
            if data_train_red["whale_id"].nunique() != 1:
                raise ValueError("Conversion of old to new whale_id is not unique.")
            id_conversion[old_id] = data_train_red["whale_id"].iloc[0]

        # Add the new data
        data_test = pd.read_csv(os.path.join(root, "beluga-id-test", "private_test_metadata.csv"))
        df_test = pd.DataFrame(
            {
                "path": data_test["path"].apply(
                    lambda x: os.path.join("beluga-id-test", "code-execution", "images", os.path.split(x)[-1])
                ),
                "image_id": range(len(data_train), len(data_train) + len(data_test)),
                "identity": data_test["original_whale_id"].apply(lambda x: id_conversion.get(x, "unknown")),
                "date": data_test["timestamp"],
                "species": "beluga_whale",
                "orientation": data_test["viewpoint"].replace({"top": "up"}),
                "split": "test",
            }
        )

        # Finalize the dataframe
        df = pd.concat((df_train, df_test)).reset_index(drop=True)
        df["encounter_id"] = utils.get_encounter_id_from_date(
            df["identity"], df["date"], self.unknown_name, unknown_time=self.unknown_time
        )
        return self.finalize_catalogue(df)


class GiraffeZebraID(DownloadURL, WildlifeDatasetWildMe):
    summary = {
        **summary_common,
        "url": "https://lila.science/datasets/great-zebra-giraffe-id",
        "publication_url": "https://aaai.org/papers/15245-15245-animal-population-censusing-at-scale-with-citizen-science-and-photographic-identification/",
        "cite": "parham2017animal",
        "animals": {"giraffe masai", "zebra plains"},
        "animals_simple": "giraffes+zebras",
        "year": 2017,
        "n_images": 6925,
        "n_images_identified": 6925,
        "n_individuals": 2056,
        "clear_photos": True,
        "pose": "double",
        "unique_pattern": True,
        "from_video": False,
        "cropped": False,
        "span": "12 days",
        "size": 10433,
        "description": "GiraffeZebraID contains images of plains zebra and Masai giraffe taken from a two-day census of Nairobi National Park with the participation of 27 different teams of citizen scientists and 55 total photographers. The photographers were recruited both from civic groups and by asking for volunteers at the entrance gate in Nairobi National Park. All volunteers were briefly trained in a collection protocol and tasked to take pictures of animals within specific regions and from specific viewpoints. These regions helped to enforce better coverage and prevent a particular area from becoming oversampled. Only images containing either zebras or giraffes were included in this dataset. All images are labeled with viewpoints and possibly rotated bounding boxes around the individual animals. All of the images in the dataset have been resized to have a maximum dimension of 3,000 pixels.",
    }
    masks_url = "imageomics/cfr-wildlife-masks/data/GiraffeZebraID"
    url = "https://lilawildlife.blob.core.windows.net/lila-wildlife/wild-me/gzgc.coco.tar.gz"
    archive = "gzgc.coco.tar.gz"

    def create_catalogue(self) -> pd.DataFrame:
        """
        Create the catalogue DataFrame for the GiraffeZebraID dataset.

        Returns:
            pd.DataFrame: A dataframe containing one row per annotation (several rows per image
            when an image contains multiple animals).
            The dataframe includes columns:

                - image_id (int): Unique annotation identifier.
                - identity (str): Individual identity label.
                - path (str): Relative path to the image file.
                - bbox (list[int]): Bounding box in the [x, y, w, h] format.
                - date (str): Capture date and time.
                - encounter_id (int): Identifier of the encounter (images of one individual without a break over 30 minutes).
                - orientation (str): Viewpoint of the animal (e.g. left, frontright, back).
                - segmentation (list[int]): Segmentation polygon. NaN when it is equal to the bounding box.
                - species (str): Species name (giraffe_masai, zebra_plains).
        """
        return self.create_catalogue_wildme("gzgc", 2020)


class HyenaID2022(DownloadURL, WildlifeDatasetWildMe):
    summary = {
        **summary_common,
        "url": "https://lila.science/datasets/hyena-id-2022/",
        "publication_url": None,
        "cite": "botswana2022",
        "animals": {"spotted hyena"},
        "animals_simple": "hyenas",
        "year": 2022,
        "n_images": 3129,
        "n_images_identified": 3129,
        "n_individuals": 256,
        "clear_photos": False,
        "pose": "multiple",
        "unique_pattern": True,
        "from_video": False,
        "cropped": False,
        "span": "unknown",
        "size": 3441,
        "description": "See the description in [BelugaID](#belugaid).",
    }
    masks_url = "imageomics/cfr-wildlife-masks/data/HyenaID2022"
    url = "https://lilawildlife.blob.core.windows.net/lila-wildlife/wild-me/hyena.coco.tar.gz"
    archive = "hyena.coco.tar.gz"

    def create_catalogue(self) -> pd.DataFrame:
        """
        Create the catalogue DataFrame for the HyenaID2022 dataset.

        Returns:
            pd.DataFrame: A dataframe containing one row per annotation
            (several rows per image when an image contains multiple animals).
            The dataframe includes columns:

                - image_id (int): Unique annotation identifier.
                - identity (str): Individual identity label.
                - path (str): Relative path to the image file.
                - bbox (list[int]): Bounding box in the [x, y, w, h] format.
                - orientation (str): Viewpoint of the animal (e.g. left, front).
                - species (str): Species name.
        """
        return self.create_catalogue_wildme("hyena", 2022)


class LeopardID2022(DownloadURL, WildlifeDatasetWildMe):
    summary = {
        **summary_common,
        "url": "https://lila.science/datasets/leopard-id-2022/",
        "publication_url": None,
        "cite": "botswana2022",
        "animals": {"leopard"},
        "animals_simple": "leopards",
        "year": 2022,
        "n_images": 6825,
        "n_images_identified": 6806,
        "n_individuals": 430,
        "clear_photos": False,
        "pose": "multiple",
        "unique_pattern": True,
        "from_video": False,
        "cropped": False,
        "span": "unknown",
        "size": 8565,
        "description": "See the description in [BelugaID](#belugaid).",
        "modifications": "Unknown animals renamed",
    }
    url = "https://lilawildlife.blob.core.windows.net/lila-wildlife/wild-me/leopard.coco.tar.gz"
    archive = "leopard.coco.tar.gz"

    def create_catalogue(self) -> pd.DataFrame:
        """
        Create the catalogue DataFrame for the LeopardID2022 dataset.

        Returns:
            pd.DataFrame: A dataframe containing one row per annotation
            (several rows per image when an image contains multiple animals).
            The dataframe includes columns:

                - image_id (int): Unique annotation identifier.
                - identity (str): Individual identity label.
                - path (str): Relative path to the image file.
                - bbox (list[int]): Bounding box in the [x, y, w, h] format.
                - orientation (str): Viewpoint of the animal (e.g. left, front).
                - species (str): Species name.
        """
        return self.create_catalogue_wildme("leopard", 2022)


class WhaleSharkID(DownloadURL, WildlifeDatasetWildMe):
    summary = {
        **summary_common,
        "url": "https://lila.science/datasets/whale-shark-id",
        "publication_url": "https://www.int-res.com/abstracts/esr/v7/n1/p39-53/",
        "cite": "holmberg2009estimating",
        "animals": {"whale shark"},
        "animals_simple": "sharks",
        "year": 2020,
        "n_images": 7693,
        "n_images_identified": 7693,
        "n_individuals": 543,
        "clear_photos": False,
        "pose": "multiple",
        "unique_pattern": True,
        "from_video": False,
        "cropped": False,
        "span": "5.4 years",
        "size": 6466,
        "description": "WhaleSharkID contains images of whale sharks and represents a collaborative effort based on the data collection and population modeling efforts conducted at Ningaloo Marine Park in Western Australia from 1995 to 2008. Images are annotated with bounding boxes around each visible whale shark and viewpoints.",
    }
    masks_url = "imageomics/cfr-wildlife-masks/data/WhaleShark"
    url = "https://lilawildlife.blob.core.windows.net/lila-wildlife/wild-me/whaleshark.coco.tar.gz"
    archive = "whaleshark.coco.tar.gz"

    def create_catalogue(self) -> pd.DataFrame:
        """
        Create the catalogue DataFrame for the WhaleSharkID dataset.

        Returns:
            pd.DataFrame: A dataframe containing one row per annotation.
            The dataframe includes columns:

                - image_id (int): Unique image identifier.
                - identity (str): Individual identity label.
                - path (str): Relative path to the image file.
                - bbox (list[int]): Bounding box.
                - date (str): Capture date and time.
                - encounter_id (int): Identifier of the encounter (images of one individual without a break over 30 minutes).
                - orientation (str): Viewpoint of the animal (left, right or back).
                - species (str): Species name.
        """
        return self.create_catalogue_wildme("whaleshark", 2020)
