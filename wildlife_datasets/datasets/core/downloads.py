import datetime
import json
import logging
import os
import shutil
import subprocess
import time
from collections.abc import Iterable
from typing import Any

import pandas as pd
import requests
from datasets import load_dataset
from pyinaturalist import get_observations

from . import utils

logger = logging.getLogger(__name__)


def check_attributes(obj, attrs: Iterable):
    for attr in attrs:
        if not hasattr(obj, attr) or getattr(obj, attr) is None:
            raise AttributeError(f"Object {obj} must have attribute {attr}.")


def json_serial(obj):
    if isinstance(obj, (datetime.datetime, datetime.date)):
        return obj.isoformat()
    raise TypeError("Type not serializable")


class DownloadURL:
    download_mode = "auto"
    url = None
    archive = None
    downloads = []
    rmtree = None
    extract_add_folder = True
    archive_exts = (".zip", ".tar", ".tar.gz", ".tgz", ".tar.bz2", ".rar", ".7z")

    @classmethod
    def _files(cls) -> list[str]:
        files = [archive for _, archive in cls.downloads]
        if cls.archive:
            files = [cls.archive] + files
        return files

    @classmethod
    def _is_archive(cls, file: str) -> bool:
        return any(file.endswith(ext) for ext in cls.archive_exts)

    @classmethod
    def _already_downloaded(cls, root: str) -> bool:
        for file in cls._files():
            if cls._is_archive(file) and os.path.exists(os.path.join(root, file)):
                return False
        return os.path.exists(os.path.join(root, cls.download_mark_name))

    @classmethod
    def _remove_downloads(cls) -> None:
        for file in cls._files():
            for path in (file, file + ".part"):
                if os.path.exists(path):
                    os.remove(path)

    @classmethod
    def _download(cls) -> None:
        if cls.url:
            if not cls.archive:
                raise ValueError("When cls.url is specified, cls.archive must also be specified")
            if not os.path.exists(cls.archive):
                utils.download_url(cls.url, cls.archive)
        for url, archive in cls.downloads:
            if not os.path.exists(archive):
                utils.download_url(url, archive)

    @classmethod
    def _extract(cls) -> None:
        if cls.archive:
            if cls._is_archive(cls.archive):
                utils.extract_archive(cls.archive)
        for _, archive in cls.downloads:
            if cls._is_archive(archive):
                if cls.extract_add_folder:
                    archive_name = archive.split(".")[0]
                    utils.extract_archive(archive, extract_path=archive_name)
                else:
                    utils.extract_archive(archive)
        for file in cls._files():
            if cls._is_archive(file):
                os.remove(file)
        if cls.rmtree:
            shutil.rmtree(cls.rmtree)


class DownloadKaggle:
    download_mode = "auto"
    kaggle_url: str
    kaggle_type: str

    def __init_subclass__(cls, **kwargs):
        super().__init_subclass__(**kwargs)
        check_attributes(cls, ["kaggle_url", "kaggle_type"])

    @classmethod
    def _download(cls):
        display_name = cls.display_name().lower()
        if cls.kaggle_type == "datasets":
            args = ["kaggle", "datasets", "download", "-d", cls.kaggle_url, "--force"]
        elif cls.kaggle_type == "competitions":
            args = ["kaggle", "competitions", "download", "-c", cls.kaggle_url, "--force"]
        else:
            raise ValueError("cls.kaggle_type must be datasets or competitions.")
        exception_text = f"""Kaggle must be setup.
            Check https://wildlifedatasets.github.io/wildlife-datasets/preprocessing#{display_name}"""
        try:
            subprocess.run(args, check=True)
        except (subprocess.CalledProcessError, FileNotFoundError) as e:
            raise RuntimeError(exception_text) from e
        if not os.path.exists(cls.archive_name()):
            raise RuntimeError(exception_text)

    @classmethod
    def _extract(cls):
        display_name = cls.display_name().lower()
        try:
            utils.extract_archive(cls.archive_name(), delete=True)
        except Exception:
            exception_text = f"""Extracting failed.
                Either the download was not completed or the Kaggle terms were not agreed with.
                Check https://wildlifedatasets.github.io/wildlife-datasets/preprocessing#{display_name}"""
            raise RuntimeError(exception_text)

    @classmethod
    def archive_name(cls):
        return cls.kaggle_url.split("/")[-1] + ".zip"


class DownloadHuggingFace:
    download_mode = "auto"
    determined_by_df: bool = False
    saved_to_system_folder: bool = True
    hf_url: str
    image_column: str = "image"

    def __init_subclass__(cls, **kwargs):
        super().__init_subclass__(**kwargs)
        check_attributes(cls, ["hf_url"])

    @classmethod
    def _download(cls, *args, **kwargs):
        load_dataset(cls.hf_url, *args, **kwargs)

    @classmethod
    def _extract(cls, **kwargs):
        pass

    def get_image(self, idx: int):
        row = self.metadata.iloc[idx]
        return self.dataset[row["split"]][int(row["hf_index"])][self.image_column]


class DownloadINaturalist:
    """
    Download images from iNaturalist for a given user or project.

    Class attributes expected to be set by subclasses:

    - root: directory where images/metadata/csv are stored
    - username: iNaturalist username (optional)
    - project_id: iNaturalist project identifier (optional)
    - query_params: additional parameters passed to `pyinaturalist.get_observations`,
      e.g. taxon_id, swlat/swlng/nelat/nelng bounding box or verifiable (optional)
    - target_species_guess: if set, only observations with this species_guess
      are downloaded; if None, all species are accepted.
    """

    download_mode = "auto"

    username: str | None = None
    project_id: int | str | None = None
    query_params: dict[str, Any] | None = None

    per_page: int = 10
    delay: float = 1.0  # seconds between API pages
    target_species_guess: list[str] | None = None

    # Only a subset of metadata to keep things small
    metadata_fields: tuple[str, ...] | None = None

    @classmethod
    def _download(cls, force=None):
        if cls.username is None and cls.project_id is None and not cls.query_params:
            raise ValueError("Provide at least one of username, project_id or query_params.")

        page = 1
        csv_records = []

        os.makedirs("images", exist_ok=True)
        os.makedirs("metadata", exist_ok=True)
        while True:
            # Build query parameters depending on what is configured
            params: dict[str, str | int] = {
                "per_page": cls.per_page,
                "page": page,
            }
            if cls.username is not None:
                params["user_login"] = cls.username
            if cls.project_id is not None:
                params["project_id"] = cls.project_id
            if cls.query_params is not None:
                params.update(cls.query_params)

            observations = get_observations(**params)

            if not observations or not observations.get("results"):
                break

            for obs in observations["results"]:
                if cls.target_species_guess is not None:
                    if obs.get("species_guess", "") not in cls.target_species_guess:
                        continue

                individual_id = obs.get("id")
                for photo in obs.get("photos", []):
                    photo_id = photo["id"]
                    url_split = photo["url"].split("/")

                    # Use the original extension
                    base_name = url_split[-1]
                    ext = os.path.splitext(base_name)[1]
                    if not ext:
                        ext = ".jpg"

                    url = "/".join(url_split[:-1]) + "/original" + ext

                    file_name_image = f"images/{individual_id}_{photo_id}{ext}"
                    file_name_metadata = f"metadata/{individual_id}_{photo_id}.json"

                    # Skip already downloaded images
                    if not os.path.exists(file_name_image):
                        img = utils.download_image(url, file_name=file_name_image)
                        if not img:
                            logger.warning(f"{url}: image download failed")
                            continue

                    if cls.metadata_fields is None:
                        selected_metadata = {key: value for key, value in obs.items() if key != "photos"}
                    else:
                        selected_metadata = {key: obs.get(key) for key in cls.metadata_fields}

                    metadata = {
                        "observation_id": individual_id,
                        "photo_id": photo_id,
                        "photo_url": url,
                        "file_name": file_name_image,
                        "photo_license": photo.get("license_code"),
                        "photo_attribution": photo.get("attribution"),
                        **selected_metadata,
                    }

                    with open(file_name_metadata, "w") as f:
                        json.dump(metadata, f, indent=4, default=json_serial)

                    csv_records.append(metadata)

            page += 1
            time.sleep(cls.delay)

        pd.DataFrame(csv_records).to_csv("metadata.csv", index=False)

    @classmethod
    def _extract(cls, *args, **kwargs):
        pass

    @classmethod
    def get_data(cls, root: str, force: bool = True, **kwargs) -> None:
        """Downloads and extracts the data. Wrapper around `cls._download` and `cls._extract.`

        Args:
            root (str): Where the data should be stored.
            force (bool, optional): It the root exists, whether it should be overwritten.
        """

        dataset_name = cls.__name__
        print(f"DATASET {dataset_name}: DOWNLOADING STARTED.")
        cls.download(root, force=force, **kwargs)
        print(f"DATASET {dataset_name}: EXTRACTING STARTED.")
        cls.extract(root, **kwargs)
        print(f"DATASET {dataset_name}: FINISHED.\n")


class DownloadObservationOrg:
    """
    Download images from Observation.org for a given species.

    Class attributes expected to be set by subclasses:

    - species_id: Observation.org species identifier
      (see https://observation.org/api/v1/species/search/?q=<name>)
    - query_params: additional API parameters, e.g. {"country": "GR"} (optional)
    - bbox: (swlat, swlng, nelat, nelng); observations outside are skipped (optional).
      The API does not filter by coordinates, so this is applied after fetching.
    """

    download_mode = "auto"

    api_url: str = "https://observation.org/api/v1"
    species_id: int | None = None
    query_params: dict[str, Any] | None = None
    bbox: tuple[float, float, float, float] | None = None

    per_page: int = 1000
    delay: float = 1.0  # seconds between API pages
    timeout: float = 60.0

    # Only a subset of metadata to keep things small
    metadata_fields: tuple[str, ...] | None = None

    @classmethod
    def _in_bbox(cls, obs: dict[str, Any]) -> bool:
        if cls.bbox is None:
            return True
        point = obs.get("point")
        if not point:
            return False
        lng, lat = point["coordinates"][:2]
        swlat, swlng, nelat, nelng = cls.bbox
        return swlat <= lat <= nelat and swlng <= lng <= nelng

    @classmethod
    def _download(cls, force: bool | None = None) -> None:
        if cls.species_id is None:
            raise ValueError("Provide species_id.")

        url = f"{cls.api_url}/species/{cls.species_id}/observations/"
        params: dict[str, Any] = {"limit": cls.per_page}
        if cls.query_params is not None:
            params.update(cls.query_params)

        csv_records = []
        os.makedirs("images", exist_ok=True)
        os.makedirs("metadata", exist_ok=True)
        while url:
            response = requests.get(url, params=params, timeout=cls.timeout)
            response.raise_for_status()
            data = response.json()

            for obs in data.get("results", []):
                if not cls._in_bbox(obs):
                    continue

                observation_id = obs["id"]
                point = obs.get("point")
                if point:
                    location = [point["coordinates"][1], point["coordinates"][0]]
                else:
                    location = None

                for photo_url in obs.get("photos", []):
                    base_name = photo_url.split("/")[-1]
                    photo_id, ext = os.path.splitext(base_name)
                    if not ext:
                        ext = ".jpg"

                    file_name_image = f"images/{observation_id}_{photo_id}{ext}"
                    file_name_metadata = f"metadata/{observation_id}_{photo_id}.json"

                    # Skip already downloaded images
                    if not os.path.exists(file_name_image):
                        img = utils.download_image(photo_url, file_name=file_name_image)
                        if not img:
                            logger.warning(f"{photo_url}: image download failed")
                            continue

                    if cls.metadata_fields is None:
                        selected_metadata = {key: value for key, value in obs.items() if key != "photos"}
                    else:
                        selected_metadata = {key: obs.get(key) for key in cls.metadata_fields}

                    metadata = {
                        "observation_id": observation_id,
                        "photo_id": photo_id,
                        "photo_url": photo_url,
                        "file_name": file_name_image,
                        "location": location,
                        **selected_metadata,
                    }

                    with open(file_name_metadata, "w") as f:
                        json.dump(metadata, f, indent=4, default=json_serial)

                    csv_records.append(metadata)

            # The next URL already contains all query parameters
            url = data.get("next")
            params = None
            if url:
                time.sleep(cls.delay)

        pd.DataFrame(csv_records).to_csv("metadata.csv", index=False)

    @classmethod
    def _extract(cls, *args: Any, **kwargs: Any) -> None:
        pass

    @classmethod
    def get_data(cls, root: str, force: bool = True, **kwargs: Any) -> None:
        """Downloads and extracts the data. Wrapper around `cls._download` and `cls._extract.`

        Args:
            root (str): Where the data should be stored.
            force (bool, optional): It the root exists, whether it should be overwritten.
        """

        dataset_name = cls.__name__
        print(f"DATASET {dataset_name}: DOWNLOADING STARTED.")
        cls.download(root, force=force, **kwargs)
        print(f"DATASET {dataset_name}: EXTRACTING STARTED.")
        cls.extract(root, **kwargs)
        print(f"DATASET {dataset_name}: FINISHED.\n")


class DownloadPrivate:
    download_mode = "private"

    @classmethod
    def _download(cls, *args, **kwargs):
        raise ValueError("This dataset is private. Contact the owner for permissions.")

    @classmethod
    def _extract(cls, **kwargs):
        pass
