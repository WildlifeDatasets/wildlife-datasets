import pandas as pd

from .core.downloads import DownloadURL
from .core.wildme import WildlifeDatasetWildMe

summary = {
    "licenses": "Community Data License Agreement – Permissive",
    "licenses_url": "https://cdla.dev/permissive-1-0/",
    "url": "https://lila.science/datasets/hyena-id-2022/",
    "publication_url": None,
    "cite": "botswana2022",
    "animals": {"spotted hyena"},
    "animals_simple": "hyenas",
    "real_animals": True,
    "original_dataset": True,
    "year": 2022,
    "n_images": 3129,
    "n_images_identified": 3129,
    "n_individuals": 256,
    "wild": True,
    "clear_photos": False,
    "pose": "multiple",
    "unique_pattern": True,
    "from_video": False,
    "cropped": False,
    "span": "unknown",
    "size": 3441,
    "description": "See the description in [BelugaID](#belugaid).",
}


class HyenaID2022(DownloadURL, WildlifeDatasetWildMe):
    summary = summary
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
