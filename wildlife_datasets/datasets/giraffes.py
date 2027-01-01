import ftplib
import os

import pandas as pd
from tqdm import tqdm

from .core import utils
from .core.wildlife_dataset import WildlifeDataset


class Giraffes(WildlifeDataset):
    download_mode = "auto"
    summary = {
        "licenses": None,
        "licenses_url": None,
        "url": "ftp://pbil.univ-lyon1.fr/pub/datasets/miele2021",
        "publication_url": "https://besjournals.onlinelibrary.wiley.com/doi/full/10.1111/2041-210X.13577",
        "cite": "miele2021revisiting",
        "animals": {"giraffe"},
        "animals_simple": "giraffes",
        "real_animals": True,
        "original_dataset": True,
        "year": 2021,
        "n_images": 1393,
        "n_images_identified": 1393,
        "n_individuals": 178,
        "wild": True,
        "clear_photos": True,
        "pose": "double",
        "unique_pattern": True,
        "from_video": True,
        "cropped": True,
        "span": "11.6 years",
        "size": 1719,
        "description": "",
    }
    masks_url = "imageomics/cfr-wildlife-masks/data/Giraffes"
    host = "pbil.univ-lyon1.fr"
    remote_root = "/pub/datasets/miele2021"

    @classmethod
    def _list_files(cls, ftp: ftplib.FTP, remote_dir: str) -> list[tuple[str, int]]:
        files = []
        for name, facts in ftp.mlsd(remote_dir, facts=["type", "size"]):
            remote_path = f"{remote_dir}/{name}"
            if facts["type"] == "dir":
                files.extend(cls._list_files(ftp, remote_path))
            elif facts["type"] == "file":
                files.append((remote_path, int(facts["size"])))
        return files

    @classmethod
    def _download(cls) -> None:
        with ftplib.FTP(cls.host, timeout=60) as ftp:
            ftp.login()
            files = cls._list_files(ftp, cls.remote_root)
        for remote_path, size in tqdm(files, desc="Giraffes"):
            # Same folder structure as created by wget in older versions
            local_path = os.path.join(cls.host, *remote_path.strip("/").split("/"))
            # Skip files which were already downloaded
            if os.path.exists(local_path) and os.path.getsize(local_path) == size:
                continue
            os.makedirs(os.path.dirname(local_path), exist_ok=True)
            utils.download_url(f"ftp://{cls.host}{remote_path}", local_path, progress=False)

    @classmethod
    def _extract(cls):
        pass

    def create_catalogue(self) -> pd.DataFrame:
        """
        Create the catalogue DataFrame for the Giraffes dataset.

        Returns:
            pd.DataFrame: A dataframe containing one row per image.
            The dataframe includes columns:

                - image_id (str): Unique image identifier.
                - identity (str): Individual identity label.
                - path (str): Relative path to the image file.
                - date (str): Capture date and time extracted from the file name.
                - encounter_id (int): Identifier of the encounter (images of one individual without a break over 30 minutes).
        """
        # Find all images in root
        root = self.get_root()
        data = utils.find_images(root)
        folders = data["path"].str.split(os.path.sep, expand=True)

        # Extract information from the folder structure
        clusters = folders.iloc[:, -2] == "clusters"
        data, folders = data[clusters], folders[clusters]

        # Finalize the dataframe
        df = pd.DataFrame(
            {
                "image_id": utils.create_id(data["file"]),
                "path": data["path"] + os.path.sep + data["file"],
                "identity": folders.iloc[:, -1],
                "date": data["file"].apply(lambda x: self.extract_date(x)),
            }
        )
        df["encounter_id"] = utils.get_encounter_id_from_date(df["identity"], df["date"], self.unknown_name)
        return self.finalize_catalogue(df)

    def extract_date(self, x: str) -> str | None:
        parts = x.split("_")
        date = parts[1]
        if date == "None":
            return None
        time = parts[2]
        return f"{date[:4]}-{date[4:6]}-{date[6:]} {time[:2]}:{time[2:4]}:{time[4:]}"
