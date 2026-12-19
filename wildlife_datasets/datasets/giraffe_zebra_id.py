import pandas as pd

from .core.downloads import DownloadURL
from .core.wildme import WildlifeDatasetWildMe

summary = {
    "licenses": "Community Data License Agreement – Permissive",
    "licenses_url": "https://cdla.dev/permissive-1-0/",
    "url": "https://lila.science/datasets/great-zebra-giraffe-id",
    "publication_url": "https://aaai.org/papers/15245-15245-animal-population-censusing-at-scale-with-citizen-science-and-photographic-identification/",
    "cite": "parham2017animal",
    "animals": {"giraffe masai", "zebra plains"},
    "animals_simple": "giraffes+zebras",
    "real_animals": True,
    "original_dataset": True,
    "year": 2017,
    "n_images": 6925,
    "n_images_identified": 6925,
    "n_individuals": 2056,
    "wild": True,
    "clear_photos": True,
    "pose": "double",
    "unique_pattern": True,
    "from_video": False,
    "cropped": False,
    "span": "12 days",
    "size": 10433,
    "description": "GiraffeZebraID contains images of plains zebra and Masai giraffe taken from a two-day census of Nairobi National Park with the participation of 27 different teams of citizen scientists and 55 total photographers. The photographers were recruited both from civic groups and by asking for volunteers at the entrance gate in Nairobi National Park. All volunteers were briefly trained in a collection protocol and tasked to take pictures of animals within specific regions and from specific viewpoints. These regions helped to enforce better coverage and prevent a particular area from becoming oversampled. Only images containing either zebras or giraffes were included in this dataset. All images are labeled with viewpoints and possibly rotated bounding boxes around the individual animals. All of the images in the dataset have been resized to have a maximum dimension of 3,000 pixels.",
}


class GiraffeZebraID(DownloadURL, WildlifeDatasetWildMe):
    summary = summary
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
                - orientation (str): Viewpoint of the animal (e.g. left, frontright, back).
                - segmentation (list[int]): Segmentation polygon. NaN when it is equal to the bounding box.
                - species (str): Species name (giraffe_masai, zebra_plains).
        """
        return self.create_catalogue_wildme("gzgc", 2020)
