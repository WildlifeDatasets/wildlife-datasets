import os

import pandas as pd

from .core.downloads import DownloadURL
from .core.wildme import WildlifeDatasetWildMe

summary = {
    "licenses": "Community Data License Agreement – Permissive",
    "licenses_url": "https://cdla.dev/permissive-1-0/",
    "url": "https://lila.science/datasets/beluga-id-2022/",
    "publication_url": None,
    "cite": "belugaid",
    "animals": {"beluga whale"},
    "animals_simple": "whales",
    "real_animals": True,
    "original_dataset": True,
    "year": 2022,
    "n_images": 9304,
    "n_images_identified": 8559,
    "n_individuals": 788,
    "wild": True,
    "clear_photos": True,
    "pose": "single",
    "unique_pattern": False,
    "from_video": False,
    "cropped": True,
    "span": "2.1 years",
    "size": 590,
    "description": "The high-quality datasets BelugaID, HyenaID2022 and LeopardID2022 were published by WildMe. They contain labelled images of beluga whales, heynas and leopards. BelugaID represents a collaborative effort based on the data collection and population modeling efforts conducted in the Cook Inlet off the cost of Alaska from 2016-2019. HyenaID2022 and LeopardID2022 represent a collaborative effort based on the data collection and population modeling efforts conducted by the Botswana Predator Conservation Trust. BelugaID contains pre-cropped high-quality images taken mostly from the top. On the other hand, HyenaID2022 and LeopardID2022 contain both day-time and night-time photos with largely various quality. In some photos, it is even difficult to spot the corresponding animal. The latter two datasets are annotated with viewpoints and bounding boxes.",
}


class BelugaID(DownloadURL, WildlifeDatasetWildMe):
    outdated_dataset = True
    summary = summary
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
        return self.finalize_catalogue(df)
