import os

import pandas as pd

from .core import utils
from .core.downloads import DownloadKaggle
from .core.wildlife_dataset import WildlifeDataset


class AAUZebraFish(DownloadKaggle, WildlifeDataset):
    summary = {
        "licenses": "Attribution 4.0 International (CC BY 4.0)",
        "licenses_url": "https://creativecommons.org/licenses/by/4.0/",
        "url": "https://www.kaggle.com/datasets/aalborguniversity/aau-zebrafish-reid",
        "publication_url": "https://openaccess.thecvf.com/content_WACVW_2020/html/w2/Haurum_Re-Identification_of_Zebrafish_using_Metric_Learning_WACVW_2020_paper.html",
        "cite": "bruslund2020re",
        "animals": {"zebrafish"},
        "animals_simple": "fish",
        "real_animals": True,
        "original_dataset": True,
        "year": 2020,
        "n_images": 6672,
        "n_images_identified": 6672,
        "n_individuals": 6,
        "wild": False,
        "clear_photos": True,
        "pose": "double",
        "unique_pattern": False,
        "from_video": True,
        "cropped": False,
        "span": "1 day",
        "size": 12093,
        "description": "Three zebrafish were placed in a small clear glass tank and a video was captured. The authors used a careful setup to ensure that the fish are approximately the same distance from the camera and that the lightning conditions are good. Frames were extracted and the three fish were manually tracked by providing bounding boxes. This was repeated two times with two different sets of fish, resulting of images of six fish in total.",
        "processing": "Kaggle required",
    }
    masks_url = "imageomics/cfr-wildlife-masks/data/AAUZebraFish"
    kaggle_url = "aalborguniversity/aau-zebrafish-reid"
    kaggle_type = "datasets"

    def create_catalogue(self) -> pd.DataFrame:
        """
        Create the catalogue DataFrame for the AAUZebraFish dataset.

        Returns:
            pd.DataFrame: A dataframe containing one row per annotation (one fish in a frame).
            The dataframe includes columns:

                - image_id (str): Unique identifier of the annotation.
                - identity (int): Individual fish identity label.
                - path (str): Relative path to the image file.
                - bbox (list[int]): Bounding box.
                - orientation (str): Direction the fish faces (left or right).
                - video (str): Name of the source video (Vid1 or Vid2).
                - frame_number (int): Frame number within the video.
                - encounter_id (int): Identifier of the individual within the video.
                - turning (bool): Whether the fish is turning.
                - occlusion (bool): Whether the fish is occluded.
                - glitch (bool): Whether the frame contains a glitch.
        """
        root = self.get_root()
        data = pd.read_csv(os.path.join(root, "annotations.csv"), sep=";")

        # Modify the bounding boxes into the required format
        columns_bbox = [
            "Upper left corner X",
            "Upper left corner Y",
            "Lower right corner X",
            "Lower right corner Y",
        ]
        bbox = data[columns_bbox].to_numpy()
        bbox[:, 2] = bbox[:, 2] - bbox[:, 0]
        bbox[:, 3] = bbox[:, 3] - bbox[:, 1]
        bbox = pd.Series(list(bbox))

        # Split additional data into a separate structure
        attributes = data["Right,Turning,Occlusion,Glitch"].str.split(",", expand=True)
        attributes.drop([0], axis=1, inplace=True)
        attributes.columns = ["turning", "occlusion", "glitch"]
        attributes = attributes.astype(int).astype(bool)

        # Split additional data into a separate structure
        orientation = data["Right,Turning,Occlusion,Glitch"].str.split(",", expand=True)[0]
        orientation.replace("1", "right", inplace=True)
        orientation.replace("0", "left", inplace=True)

        # Modify information about video sources
        video = data["Filename"].str.split("_", expand=True)[0]
        frame_number = data["Filename"].str.split("_", expand=True)[1].str.split(".", expand=True)[0].astype(int)

        # Finalize the dataframe
        df = pd.DataFrame(
            {
                "id": utils.create_id(data["Object ID"].astype(str) + data["Filename"]),
                "path": "data" + os.path.sep + data["Filename"],
                "identity": data["Object ID"],
                "video": video,
                "frame_number": frame_number,
                "bbox": bbox,
                "orientation": orientation,
            }
        )
        df = df.join(attributes)
        df.rename({"id": "image_id"}, axis=1, inplace=True)
        df["encounter_id"] = utils.get_encounter_id(df["identity"], df["video"], self.unknown_name)
        return self.finalize_catalogue(df)
