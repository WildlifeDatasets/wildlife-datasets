import os

import pandas as pd
from PIL import Image

from .core import utils
from .core.downloads import DownloadKaggle
from .core.wildlife_dataset import WildlifeDataset


class CatIndividualImages(DownloadKaggle, WildlifeDataset):
    outdated_dataset = True
    summary = {
        "licenses": "Attribution 4.0 International (CC BY 4.0)",
        "licenses_url": "https://creativecommons.org/licenses/by/4.0/",
        "url": "https://www.kaggle.com/datasets/timost1234/cat-individuals",
        "publication_url": None,
        "cite": "catindividuals",
        "animals": {"cat"},
        "animals_simple": "cats",
        "real_animals": True,
        "original_dataset": True,
        "year": 2020,
        "n_images": 13478,
        "n_images_identified": 13478,
        "n_individuals": 509,
        "wild": False,
        "clear_photos": True,
        "pose": "multiple",
        "unique_pattern": True,
        "from_video": False,
        "cropped": True,
        "span": "short",
        "size": 11000,
        "description": "The images were acquired using regular digital cameras or smartphones. The resolutions of the images ranged between 195 x 261 and 4608 x 3453 pixels. Most images of cats were acquired at public animal shelters (Taipei City Animal Protection Office, Taipei, Taiwan; and New Taipei City Government Animal Protection and Health Inspection Office, New Taipei, Taiwan) and private animal shelters in Taipei. The remaining images were collected from social media.",
        "processing": "Kaggle required",
    }
    kaggle_url = "timost1234/cat-individuals"
    kaggle_type = "datasets"

    def create_catalogue(self) -> pd.DataFrame:
        """
        Create the catalogue DataFrame for the CatIndividualImages dataset.

        Returns:
            pd.DataFrame: A dataframe containing one row per image.
            The dataframe includes columns:

                - image_id (str): Unique identifier of the image.
                - identity (int): Individual cat identity label.
                - path (str): Relative path to the image file.
        """
        # Find all images in root
        root = self.get_root()
        data = utils.find_images(root)
        folders = data["path"].str.split(os.path.sep, expand=True)

        # Remove 85 duplicate images
        idx = folders[2].isnull()
        data = data[idx]
        folders = folders[idx]

        # Finalize the dataframe
        df = pd.DataFrame(
            {
                "image_id": data["file"].apply(lambda x: os.path.splitext(x)[0]),
                "path": data["path"] + os.path.sep + data["file"],
                "identity": folders[1].astype(int),
            }
        )
        return self.finalize_catalogue(df)


class CatIndividualImagesv2(CatIndividualImages):
    outdated_dataset = False

    @classmethod
    def _extract(cls):
        super()._extract()
        cls._convert_heic_to_jpg()

    @classmethod
    def _convert_heic_to_jpg(cls):
        try:
            import pillow_heif
        except ImportError as e:
            raise ImportError(
                "Loading CatIndividualImagesv2 requires pillow-heif to convert its HEIC images. "
                "Install it via: pip install wildlife_datasets[full]"
            ) from e
        pillow_heif.register_heif_opener()

        for path, _, files in os.walk("."):
            for file in files:
                if file.lower().endswith(".heic"):
                    heic_path = os.path.join(path, file)
                    jpg_path = os.path.splitext(heic_path)[0] + ".jpg"
                    if os.path.exists(jpg_path):
                        continue
                    with Image.open(heic_path) as img:
                        img.convert("RGB").save(jpg_path, "JPEG", quality=100)
