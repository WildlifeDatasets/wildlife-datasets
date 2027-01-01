import ast
import hashlib
import http.client
import io
import json
import logging
import os
import re
import shutil
import time
import urllib.error
import urllib.request
import warnings
from collections.abc import Sequence
from contextlib import contextmanager
from datetime import datetime

import cv2
import numpy as np
import pandas as pd
import requests
from PIL import Image, ImageOps
from tqdm import tqdm

logger = logging.getLogger(__name__)


def load_image(path: str, max_size: int | None = None) -> Image.Image:
    """Loads an image.

    Args:
        path (str): Path of the image.
        max_size (Optional[int], optional): Maximal size of the image or None (no restriction).

    Returns:
        Loaded image.
    """

    # We load it with OpenCV because PIL does not apply metadata.
    img = cv2.imread(path)
    if img is None:
        # Fall back to other loading (sometimes works for non-ASCII files).
        try:
            data = np.fromfile(path, dtype=np.uint8)
            img = cv2.imdecode(data, cv2.IMREAD_COLOR)
        except Exception:
            img = None
        if img is None:
            raise ValueError(f"Image was not loaded properly: {path}")
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    img = Image.fromarray(img)
    if max_size is not None:
        w, h = img.size
        if max(w, h) > max_size:
            c = max_size / max(w, h)
            img = img.resize((int(c * w), int(c * h)))
    return img


def get_image(*args, **kwargs) -> Image.Image:
    warnings.warn(
        "get_image() is deprecated and will be removed in a future release. Use load_image() instead.",
        DeprecationWarning,
        stacklevel=2,
    )
    return load_image(*args, **kwargs)


def crop_black(img: Image.Image) -> Image.Image:
    """Crops black borders from an image.

    Args:
        img (Image): Image to be cropped.

    Returns:
        Cropped image.
    """

    y_nonzero, x_nonzero, _ = np.nonzero(np.asarray(img))
    if x_nonzero.size == 0:
        return img
    return img.crop(
        (
            int(np.min(x_nonzero)),
            int(np.min(y_nonzero)),
            int(np.max(x_nonzero)) + 1,
            int(np.max(y_nonzero)) + 1,
        )
    )


def crop_white(img: Image.Image) -> Image.Image:
    """Crops white borders from an image.

    Args:
        img (Image): Image to be cropped.

    Returns:
        Cropped image.
    """

    y_nonzero, x_nonzero, _ = np.nonzero(np.asarray(ImageOps.invert(img)))
    if x_nonzero.size == 0:
        return img
    return img.crop(
        (
            int(np.min(x_nonzero)),
            int(np.min(y_nonzero)),
            int(np.max(x_nonzero)) + 1,
            int(np.max(y_nonzero)) + 1,
        )
    )


def find_images(
    root: str, img_extensions: tuple[str, ...] = (".png", ".jpg", ".jpeg", ".tiff", ".bmp")
) -> pd.DataFrame:
    """Finds all image files in folder and subfolders.

    Args:
        root (str): The root folder where to look for images.
        img_extensions (Tuple[str, ...], optional): Image extensions to look for, by default ('.png', '.jpg', '.jpeg').

    Returns:
        Dataframe of relative paths of the images.
    """

    data = []
    for path, directories, files in os.walk(root):
        for file in files:
            if file.lower().endswith(tuple(img_extensions)):
                data.append({"path": os.path.relpath(path, start=root), "file": file})
    return pd.DataFrame(data)


def find_file_types(root: str) -> pd.Series:
    """Finds all counted file extensions in lowercase in folder and subfolders.

    Args:
        root (str): The root folder where to look for data.

    Returns:
        Dataframe of counts of the extensions.
    """

    data = []
    for path, directories, files in os.walk(root):
        for file in files:
            extension = os.path.splitext(file.lower())[1]
            data.append({"extension": extension})
    return pd.DataFrame(data).value_counts()


def create_id(string_col: pd.Series) -> pd.Series:
    """Creates unique ids from string based on MD5 hash.

    Args:
        string_col (pd.Series): List of ids.

    Returns:
        List of encoded ids.
    """

    entity_id = string_col.apply(lambda x: hashlib.md5(x.encode()).hexdigest()[:16])
    if len(entity_id.unique()) != len(entity_id):
        raise ValueError("Generated ids are not unique.")
    return entity_id


def bbox_segmentation(bbox: list[float]) -> list[float]:
    """Convert bounding box to segmentation.

    Args:
        bbox (List[float]): Bounding box in the form [x, y, w, h].

    Returns:
        Segmentation mask in the form [x1, y1, x2, y2, ...].
    """

    x1, y1, x2, y2 = xywh_to_xyxy(bbox)
    return [x1, y1, x2, y1, x2, y2, x1, y2, x1, y1]


def xyxy_to_xywh(bbox: Sequence[float]) -> list[float]:
    """Convert bounding box from [x1, y1, x2, y2] to [x, y, w, h].

    Args:
        bbox (Sequence[float]): Bounding box in the form [x1, y1, x2, y2].

    Returns:
        Bounding box in the form [x, y, w, h].
    """

    x1, y1, x2, y2 = bbox
    return [x1, y1, x2 - x1, y2 - y1]


def xywh_to_xyxy(bbox: Sequence[float]) -> list[float]:
    """Convert bounding box from [x, y, w, h] to [x1, y1, x2, y2].

    Args:
        bbox (Sequence[float]): Bounding box in the form [x, y, w, h].

    Returns:
        Bounding box in the form [x1, y1, x2, y2].
    """

    x, y, w, h = bbox
    return [x, y, x + w, y + h]


def segmentation_bbox(segmentation: list[float]) -> list[float]:
    """Convert segmentation to bounding box.

    Args:
        segmentation (List[float]): Segmentation mask in the form [x1, y1, x2, y2, ...].

    Returns:
        Bounding box in the form [x, y, w, h].
    """

    x = segmentation[0::2]
    y = segmentation[1::2]
    x_min = np.min(x)
    x_max = np.max(x)
    y_min = np.min(y)
    y_max = np.max(y)
    return [x_min, y_min, x_max - x_min, y_max - y_min]


def is_annotation_bbox(segmentation: list[float], bbox: list[float], tol: float = 0) -> bool:
    """Checks whether segmentation is bounding box.

    Args:
        segmentation (List[float]): Segmentation mask in the form [x1, y1, x2, y2, ...].
        bbox (List[float]): Bounding box in the form [x, y, w, h].
        tol (float, optional): Tolerance for difference.

    Returns:
        True if segmentation is bounding box within tolerance.
    """

    bbox_seg = bbox_segmentation(bbox)
    if len(segmentation) == len(bbox_seg):
        for x, y in zip(segmentation, bbox_seg):
            if abs(x - y) > tol:
                return False
    else:
        return False
    return True


def keypoints_to_dict(
    keypoints, names: Sequence[str], values_per_point: int = 2
) -> dict[str, tuple[float, float]] | None:
    """Converts a flat keypoints array into a dict mapping keypoint name to (x, y).

    Args:
        keypoints: Flat sequence ordered as [x1, y1, (v1,) x2, y2, (v2,) ...], or a
            missing value (e.g. `nan`).
        names (Sequence[str]): Name of each keypoint, in the same order as `keypoints`.
        values_per_point (int, optional): 2 for (x, y) points, or 3 for (x, y, visibility)
            COCO-style points. A point is omitted from the result (rather than kept as NaN)
            if its coordinates are missing, or, for the 3-value form, if visibility is 0.

    Returns:
        Dict mapping keypoint name to (x, y), or `None` if it is missing or no keypoint is present.
    """

    if is_na(keypoints):
        return None

    keypoints = np.asarray(keypoints, dtype=float)
    if keypoints.size != values_per_point * len(names):
        raise ValueError(
            f"Expected {values_per_point} * {len(names)} = {values_per_point * len(names)} values, got {keypoints.size}."
        )

    points = keypoints.reshape(-1, values_per_point)
    result = {}
    for name, point in zip(names, points):
        if values_per_point == 3:
            x, y, visibility = point
            if visibility == 0 or np.isnan(x) or np.isnan(y):
                continue
        else:
            x, y = point
            if np.isnan(x) or np.isnan(y):
                continue
        result[name] = (x, y)
    return result if result else None


class ProgressBar(tqdm):
    def update_to(self, b=1, bsize=1, tsize=None):
        if tsize is not None:
            self.total = tsize
        self.update(b * bsize - self.n)


def _download_part(url: str, part_path: str, timeout: float, progress: bool) -> None:
    start = os.path.getsize(part_path) if os.path.exists(part_path) else 0
    request = urllib.request.Request(url)
    # Ask only for the missing bytes if a partial file exists
    if start > 0:
        request.add_header("Range", f"bytes={start}-")
    try:
        response = urllib.request.urlopen(request, timeout=timeout)
    except urllib.error.HTTPError as e:
        # Server errors (5xx) are usually temporary, so they are raised as ConnectionError to be retried
        if e.code >= 500:
            raise ConnectionError(f"Server error HTTP {e.code} ({e.reason}): {url}") from e
        # 416 (Range Not Satisfiable) means that the requested start is at or beyond the end of the file
        if e.code != 416 or start == 0:
            # Other errors, such as 404, will not be resolved by retrying
            raise RuntimeError(f"Request failed with HTTP {e.code} ({e.reason}): {url}") from e
        content_range = e.headers.get("Content-Range", "")
        # The server reports the file size; if it equals the partial file, the download is complete
        if content_range == f"bytes */{start}":
            return
        # Otherwise the partial file is invalid (e.g. larger than the file), so start from scratch
        os.remove(part_path)
        return _download_part(url, part_path, timeout, progress)

    with response:
        content_length = response.headers.get("Content-Length")
        # 206 (Partial Content) means the server resumes the download, so append to the partial file
        if response.status == 206:
            mode = "ab"
        # Otherwise the server sends the whole file, so overwrite the partial file
        else:
            start = 0
            mode = "wb"
        total = start + int(content_length) if content_length else None
        desc = url.split("/")[-1]
        with ProgressBar(
            total=total, initial=start, unit="B", unit_scale=True, miniters=1, desc=desc, disable=not progress
        ) as t:
            with open(part_path, mode) as file:
                while True:
                    chunk = response.read(1024 * 1024)
                    if not chunk:
                        break
                    file.write(chunk)
                    t.update(len(chunk))

    size = os.path.getsize(part_path)
    # Raised as ConnectionError so that download_url retries and resumes
    if total is not None and size != total:
        raise ConnectionError(f"Downloaded {size} bytes, expected {total}: {url}")


def _is_retryable(error: Exception) -> bool:
    # Connection problems are retried; HTTP errors are already converted in _download_part
    return isinstance(error, (urllib.error.URLError, TimeoutError, ConnectionError, http.client.IncompleteRead))


def download_url(url: str, output_path: str, timeout: float = 60, retries: int = 5, progress: bool = True) -> None:
    part_path = output_path + ".part"
    for attempt in range(retries + 1):
        try:
            _download_part(url, part_path, timeout, progress)
            break
        except Exception as e:
            if not _is_retryable(e):
                raise RuntimeError(
                    f"Download failed: {url}\n"
                    f"Running the same command again will probably not help. Check that the URL is still valid. "
                    f"Alternatively, download the file manually and save it as {os.path.abspath(output_path)}."
                ) from e
            if attempt == retries:
                raise RuntimeError(
                    f"Download not finished after {retries} retries: {url}\n"
                    f"The partial file is kept at {os.path.abspath(part_path)}. "
                    f"Run the same command again to resume the download. "
                    f"If it keeps failing, delete the partial file to start from scratch, "
                    f"or download the file manually and save it as {os.path.abspath(output_path)}."
                ) from e
            logger.warning(f"Download interrupted ({e}), resuming. Attempt {attempt + 1}/{retries}.")
            time.sleep(5)
    if os.path.getsize(part_path) == 0:
        os.remove(part_path)
        raise RuntimeError(
            f"Downloaded file is empty: {url}\n"
            f"Run the same command again later. "
            f"If it keeps failing, download the file manually and save it as {os.path.abspath(output_path)}."
        )
    os.replace(part_path, output_path)


def extract_archive(archive, extract_path=".", delete=False):
    shutil.unpack_archive(archive, extract_path)
    if delete:
        os.remove(archive)


@contextmanager
def data_directory(dir):
    """
    Changes context such that data directory is used as current work directory.
    Data directory is created if it does not exist.
    """
    current_dir = os.getcwd()
    if not os.path.exists(dir):
        os.makedirs(dir)
    os.chdir(dir)
    try:
        yield
    finally:
        os.chdir(current_dir)


def gdown_download(url, archive, exception_text=""):
    try:
        import gdown
    except ImportError as e:
        raise ImportError(
            "Downloading this dataset requires gdown. Install it via: pip install wildlife_datasets[full]"
        ) from e

    gdown.download(url, archive, quiet=False)
    if not os.path.exists(archive):
        raise RuntimeError(exception_text)


def get_split(x, data_train, data_test):
    if x in data_train:
        return "train"
    elif x in data_test:
        return "test"
    else:
        return np.nan


def get_image_date(path: str, shorten: bool = True) -> str | None:
    """Reads the capture time of an image from its EXIF.

    The modification time (tag 306) is ignored because it changes when the image is edited.

    Args:
        path (str): Path to the image.
        shorten (bool, optional): Whether to return only the day.

    Returns:
        Date as `YYYY-MM-DD` or `YYYY-MM-DD HH:MM:SS`. None if there is no valid capture time.
    """
    try:
        exif = Image.open(path).getexif().get_ifd(0x8769)
    except Exception:
        return None

    for tag in (36867, 36868):
        value = exif.get(tag)
        if isinstance(value, bytes):
            value = value.decode(errors="ignore")
        if not isinstance(value, str):
            continue
        try:
            date = datetime.strptime(value.strip("\x00 "), "%Y:%m:%d %H:%M:%S")
        except ValueError:
            continue
        if shorten:
            return date.strftime("%Y-%m-%d")
        return date.strftime("%Y-%m-%d %H:%M:%S")
    return None


def yolo_to_pascalvoc(x_c, y_c, w, h, W, H):
    x_min = int((x_c - w / 2) * W)
    y_min = int((y_c - h / 2) * H)
    x_max = int((x_c + w / 2) * W)
    y_max = int((y_c + h / 2) * H)
    return x_min, y_min, x_max, y_max


def download_image(url, headers=None, file_name=None):
    response = requests.get(url, headers=headers)
    if response.status_code == 200:
        img = Image.open(io.BytesIO(response.content))
        if file_name is not None:
            with open(file_name, "wb") as f:
                f.write(response.content)
        return img
    elif response.status_code == 404:
        logger.warning(f"Image not found (404). Skipping... {url}")
    else:
        message = f"Failed to download image with status code {response.status_code}. {url}"
        try:
            details = response.content.decode("utf-8")
            details = details.split("<Details>")[1]
            details = details.split("</Details>")[0]
            message += f" {details}"
        except Exception:
            pass
        logger.warning(message)
    return None


def parse_bbox_mask(x):
    if not isinstance(x, str):
        return x
    try:
        return ast.literal_eval(x)
    except (ValueError, SyntaxError):
        pass
    # Missing values are saved as nan, which only json can parse (as NaN)
    try:
        return json.loads(re.sub(r"\bnan\b", "NaN", x))
    except ValueError:
        raise ValueError(f"Invalid bbox or mask value: {x}")


def strip_suffixes(x: str, suffixes: list[str]) -> str:
    suffixes = suffixes + [x.lower() for x in suffixes]
    while any(x.lower().endswith(ext) for ext in suffixes):
        for ext in suffixes:
            if x.lower().endswith(ext):
                x = x[: -len(ext)].strip()
                break
    return x


def get_persistent_id(paths: pd.Series) -> pd.Series:
    folders = paths.str.split(os.path.sep, expand=True)
    counts = folders.nunique()
    varying = counts[counts > 1]
    if varying.empty:
        if len(paths) == 1:
            return create_id(paths.str.split(os.path.sep).apply(lambda x: "/".join(x)))
        raise ValueError("All entries are the same")
    idx = varying.index.min()
    return create_id(paths.str.split(os.path.sep).apply(lambda x: "/".join(x[idx:])))


def merge_one_to_one(left: pd.DataFrame, right: pd.DataFrame, **kwargs) -> pd.DataFrame:
    """Merges two dataframes and checks that no row was lost or repeated.

    Args:
        left (pd.DataFrame): The first dataframe.
        right (pd.DataFrame): The second dataframe.
        **kwargs: Arguments of `pd.merge` such as `on`.

    Returns:
        Merged dataframe with the same number of rows as both inputs.
    """

    df = pd.merge(left, right, how="inner", validate="one_to_one", **kwargs)
    if len(df) != len(left) or len(df) != len(right):
        raise ValueError(f"Rows were lost in a merge. Sizes: left {len(left)}, right {len(right)}, merged {len(df)}.")
    return df


def get_encounter_id(identity: pd.Series, video: pd.Series, unknown_name: str = "unknown") -> pd.Series:
    """Creates encounter ids, one for each combination of identity and video.

    Args:
        identity (pd.Series): Identities of the individuals.
        video (pd.Series): Video identifiers with the same index as `identity`.
        unknown_name (str, optional): Name of the unknown class.

    Returns:
        Integer encounter ids, missing for unknown identities and missing videos.
    """

    df = pd.DataFrame({"identity": identity, "video": video})
    known = df["identity"].notnull() & (df["identity"] != unknown_name) & df["video"].notnull()
    encounter_id = df[known].groupby(["identity", "video"]).ngroup()
    return encounter_id.reindex(df.index).astype("Int64")


def get_encounter_id_from_date(
    identity: pd.Series,
    date: pd.Series,
    unknown_name: str = "unknown",
    max_gap: str = "30min",
    unknown_time: str = "raise",
) -> pd.Series:
    """Creates encounter ids based on the time between images of the same individual.

    A new encounter starts when the previous image of the individual is older than `max_gap`.
    The time 00:00:00 is understood as an unknown time and handled by `unknown_time`.

    Args:
        identity (pd.Series): Identities of the individuals.
        date (pd.Series): Capture dates and times with the same index as `identity`.
        unknown_name (str, optional): Name of the unknown class.
        max_gap (str, optional): Maximal time between two consecutive images of one encounter.
        unknown_time (str, optional): What to do with images of known individuals with an unknown time.
            `raise` raises an error.
            `ignore` leaves their encounter ids missing.
            `one_per_day` creates one encounter for each individual and day.
            `one_per_image` creates one encounter for each image.

    Returns:
        Integer encounter ids, missing for unknown identities, missing dates and ignored unknown times.
    """

    options = ["raise", "ignore", "one_per_day", "one_per_image"]
    if unknown_time not in options:
        raise ValueError(f"unknown_time must be one of {options}, got {unknown_time}.")

    df = pd.DataFrame({"identity": identity.to_numpy(), "date": pd.to_datetime(date).to_numpy()})
    known = df["identity"].notnull() & (df["identity"] != unknown_name) & df["date"].notnull()
    df_known = df[known].sort_values(["identity", "date"])

    midnight = df_known["date"].dt.normalize()
    has_unknown_time = df_known["date"] == midnight
    n_unknown_time = has_unknown_time.sum()
    if n_unknown_time > 0 and unknown_time == "raise":
        raise ValueError(
            f"{n_unknown_time} of {len(df_known)} images have the time 00:00:00, which usually means an unknown time. "
            f"Specify unknown_time as one of {options[1:]}."
        )
    if unknown_time == "ignore":
        df_known = df_known[~has_unknown_time]
        has_unknown_time = has_unknown_time[~has_unknown_time]

    new_identity = df_known["identity"] != df_known["identity"].shift()
    time_gap = df_known["date"].diff()
    new_encounter = new_identity | (time_gap > pd.Timedelta(max_gap))

    # Images with known and unknown times are never in the same encounter
    previous_unknown_time = has_unknown_time.shift(fill_value=False)
    new_encounter = new_encounter | (has_unknown_time != previous_unknown_time)
    if unknown_time == "one_per_day":
        different_day = time_gap != pd.Timedelta(0)
        new_encounter = new_encounter | (has_unknown_time & different_day)
    elif unknown_time == "one_per_image":
        new_encounter = new_encounter | has_unknown_time
    encounter_id = new_encounter.cumsum() - 1

    encounter_id = encounter_id.reindex(df.index).astype("Int64")
    encounter_id.index = identity.index
    return encounter_id


def find_corrupted_images(root: str) -> list[str]:
    images = find_images(root)
    names = images["path"].str.cat(images["file"], sep=os.path.sep)
    corrupted = []
    for name in tqdm(names):
        try:
            load_image(os.path.join(root, name))
        except Exception:
            corrupted.append(name)
    return corrupted


def delete_corrupted_images(
    root: str, corrupted: list[str], img_extensions: tuple[str, ...] = (".png", ".jpg", ".jpeg")
) -> None:

    for name in corrupted:
        full_name = os.path.join(root, name)
        if os.path.exists(full_name) and name.lower().endswith(img_extensions):
            try:
                load_image(full_name)
                logger.warning(f"File is not corrupted: {full_name}")
            except ValueError:
                os.remove(full_name)


def is_na(x) -> bool:
    return x is None or (np.isscalar(x) and pd.isna(x))
