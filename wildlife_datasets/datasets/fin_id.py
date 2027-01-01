import json
from pathlib import Path

import pandas as pd

from .core import utils
from .core.downloads import DownloadURL
from .core.wildlife_dataset import WildlifeDataset


class FinID20(DownloadURL, WildlifeDataset):
    """FinID-20 full-scene images with fin bounding boxes, eye keypoints and published splits."""

    summary = {
        "licenses": "Other",
        "licenses_url": "https://zenodo.org/records/16786268",
        "url": "https://zenodo.org/records/16786268",
        "publication_url": "https://www.sciencedirect.com/science/article/pii/S1574954125004054",
        "cite": "barnhill2025advances",
        "animals": {"killer whale"},
        "animals_simple": "whales",
        "real_animals": True,
        "original_dataset": True,
        "year": 2025,
        "n_images": 500,
        "n_images_identified": 500,
        "n_individuals": 20,
        "wild": True,
        "pose": "double",
        "from_video": False,
        "cropped": False,
        "span": "12.3 years",
        "size": 1000,
        "description": (
            "FinID-20 is a dataset for identifying individual Bigg’s killer whales from dorsal-fin photographs. It includes 25 fin crops for each of 20 whales, along with the corresponding full-scene photographs and predefined training, validation, and test splits."
        ),
    }
    url = "https://zenodo.org/records/16786268/files/finId-20.zip?download=1"
    archive = "finId-20.zip"

    def create_catalogue(self) -> pd.DataFrame:
        """
        Create the catalogue DataFrame for the FinID20 dataset.

        The dataset contains full-scene images with fin bounding boxes. Fin crops
        can be loaded via `view="bbox"`. Twenty images contain also eye keypoint.

        Returns:
            pd.DataFrame: A dataframe containing one row per image.
            The dataframe includes columns:

                - image_id (str): Unique image identifier.
                - identity (str): Individual identity label.
                - path (str): Relative path to the image file.
                - bbox (list[float]): Fin bounding box. Automatic use via `view="bbox"`.
                - date (str): Anonymized (shifted) date of the image.
                - encounter_id (int): Identifier of the encounter (images of one individual from one day).
                - keypoints (dict[str, tuple[float, float]]): Mapping from keypoint name (eye) to its (x, y) coordinates.
                - orientation (str): Side of the fin (left or right).
                - species (str): Species name (killer whale).
                - split (str): Original split (train, val or test).
                - photographer (str): Anonymized photographer.
                - location (str): Anonymized location.
                - age (float): Age of the individual at the time of capture.
                - gender (str): Gender of the individual.
                - image_quality (int): Quality of the image.
        """

        root = Path(self.get_root())
        crop_dir = Path("cropped_images")
        bboxes, keypoints = self._read_annotations(root / "project.json")
        records = []
        for crop, split in self._read_splits(root / crop_dir):
            scene_name = f"{crop.stem.split('_', 2)[-1]}.JPG"
            records.append(
                {
                    "image_id": crop.stem,
                    "path": str(Path("Images") / scene_name),
                    "identity": crop.parent.name,
                    "species": "killer whale",
                    "split": split,
                    "bbox": bboxes[scene_name],
                    "keypoints": keypoints.get(scene_name),
                    "file_name": scene_name,
                }
            )
        df = pd.DataFrame.from_records(records)

        metadata = pd.read_csv(root / "metadata.csv")
        metadata = metadata.rename(
            columns={
                "AnonymizedFilename": "file_name",
                "AnonymizedDate": "date",
                "Photographer": "photographer",
                "Location": "location",
                "Age": "age",
                "Sex": "gender",
                "Score": "image_quality",
                "Side": "orientation",
            }
        )
        metadata = metadata.drop(columns=["AnonymizedLabel"])
        metadata["gender"] = metadata["gender"].str.lower()
        metadata["orientation"] = metadata["orientation"].str.lower()
        metadata["image_quality"] = metadata["image_quality"].map({4: 1, 3: 2, 2: 3, 1: 4})
        metadata["age"] = metadata["age"].astype(float)

        df = pd.merge(df, metadata, on="file_name", how="left")
        df = df.drop(columns=["file_name"])
        df["encounter_id"] = utils.get_encounter_id(df["identity"], df["date"], self.unknown_name)
        return self.finalize_catalogue(df)

    @staticmethod
    def _read_annotations(path: Path) -> tuple[dict[str, list[float]], dict[str, dict[str, tuple[float, float]]]]:
        with open(path) as file:
            project = json.load(file)
        bboxes = {}
        keypoints = {}
        for entry in project["imageMap"]:
            for box in entry["value"]["boxes"]:
                if box["label"] == "fin":
                    bboxes[entry["key"]] = [box["x"], box["y"], box["width"], box["height"]]
                elif box["label"] == "eye":
                    x = box["x"] + box["width"] / 2
                    y = box["y"] + box["height"] / 2
                    keypoints[entry["key"]] = {"eye": (x, y)}
        return bboxes, keypoints

    @staticmethod
    def _read_splits(crop_dir: Path) -> list[tuple[Path, str]]:
        entries = []
        for split in ("train", "val", "test"):
            manifest = pd.read_csv(crop_dir / f"{split}.csv", usecols=["Filepath"], dtype=str, keep_default_na=False)
            entries.extend((Path(filename.lstrip("/")), split) for filename in manifest["Filepath"])
        return entries
