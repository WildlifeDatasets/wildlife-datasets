import os

import pandas as pd

from .core.downloads import DownloadURL
from .core.utils import find_images, get_image_date, merge_one_to_one, parse_bbox_mask, xyxy_to_xywh
from .core.wildlife_dataset import WildlifeDataset


def convert_bbox(s: str | float) -> list[float] | None:
    if pd.isnull(s):
        return None
    bbox = parse_bbox_mask(s)
    return xyxy_to_xywh(bbox)


def convert_rle(s: str | float) -> dict | None:
    if pd.isnull(s):
        return None
    size_str, counts = s.split(":", 1)
    height, width = map(int, size_str.split("x"))
    return {"size": [height, width], "counts": counts.strip("'")}


class GCN_ID(DownloadURL, WildlifeDataset):
    summary = {
        "licenses": "Attribution 4.0 International (CC BY 4.0)",
        "licenses_url": "https://creativecommons.org/licenses/by/4.0/",
        "url": "https://zenodo.org/records/18000809",
        "publication_url": "https://bmva-archive.org.uk/bmvc/2025/assets/workshops/MVCC/Paper_13/paper.pdf",
        "cite": "rosa2025gcn",
        "animals": {"great crested newt"},
        "animals_simple": "newts",
        "real_animals": True,
        "original_dataset": True,
        "year": 2025,
        "n_images": 1232,
        "n_images_identified": 1232,
        "n_individuals": 197,
        "wild": False,
        "clear_photos": True,
        "pose": "single",
        "unique_pattern": True,
        "from_video": False,
        "cropped": False,
        "span": "1 month",
        "size": 805,
        "description": "GCN_ID contains images of great crested newts (Triturus cristatus), a protected amphibian species in Europe, whose individuals can be identified by the unique orange-yellow underbelly markings with black blotches. The newts were live-captured by funnel traps in eight ponds near Cambridge, UK, during surveys between May and June 2024. The captured newts were placed in a small transparent container, which was inverted to photograph the underbelly by a smartphone at different angles and lighting levels. The dataset contains 1,232 images of 206 individuals, together with bounding boxes and segmentation masks obtained by GroundingDINO and SAM-2. The original release also contains videos, which are not included.",
    }
    downloads = [
        ("https://zenodo.org/records/18000809/files/Raw_Data.zip?download=1", "Raw_Data.zip"),
        ("https://zenodo.org/records/18000809/files/metadata.csv?download=1", "metadata.csv"),
    ]

    def create_catalogue(self) -> pd.DataFrame:
        """
        Create the catalogue DataFrame for the GCN_ID dataset.

        The identity is taken from the `recapture_id` column, which links encounters
        of the same newt across surveys. The original `identity` column is kept
        as `encounter_id`.

        Returns:
            pd.DataFrame: A dataframe containing one row per image.
            The dataframe includes columns:

                - image_id (int): Unique image identifier.
                - identity (int): Individual identity label.
                - path (str): Relative path to the image file.
                - bbox (list): Bounding box [x, y, w, h].
                - segmentation (dict): Segmentation mask in the RLE format.
                - encounter_id (int): Identifier of a single encounter (capture).
                - survey (int): Survey number.
                - date (str): Capture date and time extracted from the image metadata.
        """

        root = self.get_root()
        data = find_images(root)
        folders = data["path"].str.split(os.path.sep, expand=True)
        df_images = pd.DataFrame(
            {
                "path": data["path"] + os.path.sep + data["file"],
                "code": folders.iloc[:, -1].astype(str) + data["file"].astype(str),
            }
        )

        df = pd.read_csv(os.path.join(root, "metadata.csv"))
        df["code"] = df["identity"].astype(str) + df["file_name"]
        df = merge_one_to_one(df, df_images, on="code")
        df = df.rename(
            {
                "Unnamed: 0": "image_id",
                "identity": "encounter_id",
                "recapture_id": "identity",
                "segmentation_mask_rle": "segmentation",
            },
            axis=1,
        )
        df = df.drop(["file_name", "code"], axis=1)
        df["bbox"] = df["bbox"].apply(convert_bbox)
        df["segmentation"] = df["segmentation"].apply(convert_rle)
        df["date"] = [get_image_date(os.path.join(root, p), shorten=False) for p in df["path"]]

        return self.finalize_catalogue(df)
