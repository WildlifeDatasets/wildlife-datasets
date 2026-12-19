import pandas as pd

from .core.downloads import DownloadURL
from .core.wildme import WildlifeDatasetWildMe

summary = {
    "licenses": "Community Data License Agreement – Permissive",
    "licenses_url": "https://cdla.dev/permissive-1-0/",
    "url": "https://lila.science/datasets/leopard-id-2022/",
    "publication_url": None,
    "cite": "botswana2022",
    "animals": {"leopard"},
    "animals_simple": "leopards",
    "real_animals": True,
    "original_dataset": True,
    "year": 2022,
    "n_images": 6825,
    "n_images_identified": 6806,
    "n_individuals": 430,
    "wild": True,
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


class LeopardID2022(DownloadURL, WildlifeDatasetWildMe):
    summary = summary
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
