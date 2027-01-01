import os
import shutil
import subprocess

import pandas as pd

from .core import utils
from .core.wildlife_dataset import WildlifeDataset


class SMALST(WildlifeDataset):
    download_mode = "manual"
    summary = {
        "licenses": "Other",
        "licenses_url": "https://github.com/silviazuffi/smalst/blob/master/LICENSE_SMAL_MODEL.txt",
        "url": "https://github.com/silviazuffi/smalst",
        "publication_url": "https://openaccess.thecvf.com/content_ICCV_2019/html/Zuffi_Three-D_Safari_Learning_to_Estimate_Zebra_Pose_Shape_and_Texture_ICCV_2019_paper.html",
        "cite": "zuffi2019three",
        "animals": {"zebra"},
        "animals_simple": "zebras",
        "real_animals": False,
        "original_dataset": True,
        "year": 2019,
        "n_images": 12850,
        "n_images_identified": 12850,
        "n_individuals": 10,
        "wild": False,
        "clear_photos": True,
        "pose": "multiple",
        "unique_pattern": True,
        "from_video": False,
        "cropped": False,
        "span": "artificial",
        "size": 11978,
        "description": "SMALST is a unique dataset because it does not contain images of real animals. Instead, the authors used the SMALR method to render 3D models of artificial Grevy's zebras from real zebra images. Then they used projections to generate multiple zebra images from each 3D model. Finally, they put the generated image on some background images. The advantages of this approach are the possibility to generate infinite numbre of images and to have precise segmentations for free. The disadvantage is that the images are computer-generated and placed in non-real background.",
        "processing": "Manual download + Only linux: extracting",
    }
    url = "https://drive.google.com/uc?id=1yVy4--M4CNfE5x9wUr1QBmAXEcWb6PWF"
    archive = "zebra_training_set.zip"

    @classmethod
    def _download(cls):
        exception_text = """Dataset must be downloaded manually.
            Check https://wildlifedatasets.github.io/wildlife-datasets/download_notes#smalst"""
        raise RuntimeError(exception_text)
        # utils.gdown_download(cls.url, cls.archive, exception_text)

    @classmethod
    def _extract(cls):
        exception_text = """Extracting works only on Linux. Please extract it manually.
            Check https://wildlifedatasets.github.io/wildlife-datasets/download_notes#smalst"""
        if os.name == "posix":
            subprocess.run(["jar", "xvf", cls.archive], check=True)
            os.remove(cls.archive)
            shutil.rmtree(os.path.join("zebra_training_set", "annotations"))
            shutil.rmtree(os.path.join("zebra_training_set", "texmap"))
            shutil.rmtree(os.path.join("zebra_training_set", "uvflow"))

        else:
            raise RuntimeError(exception_text)

    def create_catalogue(self) -> pd.DataFrame:
        """
        Create the catalogue DataFrame for the SMALST dataset.

        Returns:
            pd.DataFrame: A dataframe containing one row per image.
            The dataframe includes columns:

                - image_id (int): Unique image identifier.
                - identity (str): Individual identity label.
                - path (str): Relative path to the image file.
                - segmentation (str): Relative path to the segmentation image (background subtracted).
        """
        # Find all images in root
        root = self.get_root()
        data = utils.find_images(os.path.join(root, "zebra_training_set", "images"))

        # Extract information about the images
        path = data["file"].str.strip("zebra_")
        data["identity"] = path.str[0]
        data["image_id"] = [int(p[1:].strip("_frame_").split(".")[0]) for p in path]
        data["path"] = "zebra_training_set" + os.path.sep + "images" + os.path.sep + data["file"]
        data = data.drop(["file"], axis=1)

        # Find all masks in root
        masks = utils.find_images(os.path.join(root, "zebra_training_set", "bgsub"))

        # Extract information about the images
        path = masks["file"].str.strip("zebra_")
        masks["image_id"] = [int(p[1:].strip("_frame_").split(".")[0]) for p in path]
        masks["segmentation"] = "zebra_training_set" + os.path.sep + "bgsub" + os.path.sep + masks["file"]
        masks = masks.drop(["path", "file"], axis=1)

        # Finalize the dataframe
        df = pd.merge(data, masks, on="image_id", how="left")
        return self.finalize_catalogue(df)
