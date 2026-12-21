from __future__ import annotations

import gzip
import json
import posixpath
from collections import defaultdict
from collections.abc import Iterator, Mapping, Sequence
from pathlib import Path

import numpy as np
import pandas as pd
from huggingface_hub import constants, hf_hub_download, snapshot_download
from huggingface_hub.file_download import repo_folder_name
from huggingface_hub.utils import LocalEntryNotFoundError
from PIL import Image, ImageOps
from pycocotools import mask as mask_utils

from .utils import parse_bbox_mask, xywh_to_xyxy

Segmentation = list | tuple | dict | str | Path | np.ndarray | float | None

COMMITS_FILE = "wildlife_datasets_commits.json"


class MaskReader(Mapping):
    """Loads segmentation masks and their metadata.

    Masks are indexed by annotation ID and decoded on demand.
    The masks can be loaded from a local directory or from
    the Hugging Face cache using `from_cache`.
    """

    def __init__(self, path: str | Path) -> None:
        path = Path(path)
        with gzip.open(path / "masks.json.gz", "rt", encoding="utf-8") as stream:
            payload = json.load(stream)
        if payload.get("format") != "cfr-mask-rle-v1":
            raise ValueError("Expected a cfr-mask-rle-v1 release file.")
        self._records = {}
        for record in payload["annotations"]:
            key = str(record["annotation_id"])
            if key in self._records:
                raise ValueError(f"Duplicate mask annotation ID: {key}")
            self._records[key] = record
        annotations = pd.read_parquet(path / "metadata.parquet")
        required = {
            "annotation_id",
            "source_image",
            "source_size_wh",
            "source_crop_xyxy",
            "source_transform",
            "input_size_wh",
            "accepted",
        }
        if not required.issubset(annotations.columns):
            raise ValueError(f"Mask metadata is missing columns: {sorted(required - set(annotations.columns))}")
        annotations["annotation_id"] = annotations["annotation_id"].astype(str)
        if not annotations["annotation_id"].is_unique:
            raise ValueError("Duplicate mask annotation ID in metadata.parquet.")
        self.annotations = annotations.set_index("annotation_id", drop=False)
        if set(self.annotations.index) != set(self._records):
            raise ValueError("Mask and metadata annotation IDs differ; use files from the same release revision.")
        accepted = [self.is_present(key) for key in self.annotations.index]
        if not np.array_equal(self.annotations["accepted"].to_numpy(), accepted):
            raise ValueError("Mask and metadata acceptance flags differ.")

    @classmethod
    def from_cache(cls, path: str) -> MaskReader | None:
        """Loads segmentation masks from the Hugging Face cache.

        Nothing is downloaded. The masks are downloaded into the cache by
        `WildlifeDataset.download_masks` or `WildlifeDataset.download_additional_data`,
        which also record the commit they were downloaded from. The masks are loaded
        from this commit.

        Args:
            path (str): Hugging Face dataset repository followed by the folder with the masks,
                for example `imageomics/cfr-wildlife-masks/data/NyalaData`.

        Returns:
            MaskReader or None: Reader containing the available masks,
                or None if the masks are not cached.
        """

        owner, repo, folder = path.split("/", 2)
        repo_id = f"{owner}/{repo}"
        commit = _read_commits(repo_id).get(folder)
        if commit is None:
            return None
        try:
            for name in ("masks.json.gz", "metadata.parquet"):
                file_name = hf_hub_download(
                    repo_id=repo_id,
                    filename=f"{folder}/{name}",
                    repo_type="dataset",
                    revision=commit,
                    local_files_only=True,
                )
        except LocalEntryNotFoundError:
            return None
        return cls(Path(file_name).parent)

    @staticmethod
    def download(path: str, revision: str = "main") -> None:
        """Downloads segmentation masks into the Hugging Face cache and records their commit.

        Only the folder with the masks is downloaded. The recorded commits of other folders are not changed.

        Args:
            path (str): Hugging Face dataset repository followed by the folder with the masks,
                for example `imageomics/cfr-wildlife-masks/data/NyalaData`.
            revision (str, optional): Branch, tag or commit hash to download the masks from.
        """

        owner, repo, folder = path.split("/", 2)
        repo_id = f"{owner}/{repo}"
        snapshot_path = snapshot_download(
            repo_id=repo_id,
            repo_type="dataset",
            revision=revision,
            allow_patterns=f"{folder}/*",
        )
        snapshot_path = Path(snapshot_path)
        for name in ("masks.json.gz", "metadata.parquet"):
            if not (snapshot_path / folder / name).exists():
                raise ValueError(f"No masks found in {path} at revision {revision}.")
        commits = _read_commits(repo_id)
        commits[folder] = snapshot_path.name
        _write_commits(repo_id, commits)

    @staticmethod
    def delete(path: str) -> None:
        """Deletes the recorded commit of segmentation masks, so that they are no longer loaded.

        The files stay in the Hugging Face cache, because they may be shared with other commits.

        Args:
            path (str): Hugging Face dataset repository followed by the folder with the masks,
                for example `imageomics/cfr-wildlife-masks/data/NyalaData`.
        """

        owner, repo, folder = path.split("/", 2)
        repo_id = f"{owner}/{repo}"
        commits = _read_commits(repo_id)
        if commits.pop(folder, None) is not None:
            _write_commits(repo_id, commits)

    def __getitem__(self, key: str) -> np.ndarray | None:
        record = self._records[str(key)]
        if not self.is_present(key):
            return None
        result = mask_utils.decode(record["segmentation"])
        if result.ndim != 2:
            raise ValueError(f"Expected one 2-D mask for annotation {key}.")
        return result.astype(bool)

    def __contains__(self, key: object) -> bool:
        return str(key) in self._records

    def __iter__(self) -> Iterator[str]:
        return iter(self._records)

    def __len__(self) -> int:
        return len(self._records)

    def is_present(self, key: str) -> bool:
        """Checks whether an annotation has an available segmentation mask.

        Args:
            key (str): Annotation ID.

        Returns:
            bool: Whether an accepted mask is available.
        """
        return bool(self._records[str(key)]["present"])

    def match(self, catalogue: pd.DataFrame, *, path_col: str = "path") -> list[str | None]:
        """Matches dataset records to segmentation mask annotations.

        Matching is based on image paths and, when necessary, bounding boxes or image IDs.

        Args:
            catalogue (pd.DataFrame): Dataset records to match.
            path_col (str, optional): Column containing image paths.

        Returns:
            list: Annotation IDs corresponding to dataset records.
                Unmatched records are represented by None.
        """
        by_filename = defaultdict(list)
        for key, row in self.annotations.iterrows():
            if pd.notna(row["source_image"]):
                source = _path(row["source_image"])
                by_filename[source.rsplit("/", 1)[-1]].append((key, source))
        ids = []
        for _, row in catalogue.iterrows():
            path = _path(row[path_col])
            entries = by_filename[path.rsplit("/", 1)[-1]]
            exact = [key for key, source in entries if path == source]
            candidates = exact or [
                key for key, source in entries if path.endswith("/" + source) or source.endswith("/" + path)
            ]
            if len(candidates) > 1:
                same_id = [key for key in candidates if key == str(row.get("image_id"))]
                box = _bbox_to_xyxy(row.get("bbox"))
                if box is not None:
                    same_box = [
                        key
                        for key in candidates
                        if (source_box := _vector(self.annotations.loc[key, "source_crop_xyxy"], 4)) is not None
                        and np.allclose(box, source_box, atol=1, rtol=0)
                    ]
                    candidates = same_box or same_id
                elif same_id:
                    candidates = same_id
            if len(candidates) > 1:
                raise ValueError(f"Ambiguous mask match for {path}; check the source path and bounding box.")
            ids.append(candidates[0] if candidates else None)
        return ids

    def _source_mask(
        self, key: str, image_size: tuple[int, int], bbox: Sequence[float] | str | None = None
    ) -> np.ndarray | None:
        """Restores a segmentation mask to the original image coordinates.

        Args:
            key (str): Annotation ID.
            image_size (tuple): Original image dimensions (width, height).
            bbox (list, optional): Bounding box [x, y, w, h] used when the
                published metadata has no crop coordinates.

        Returns:
            np.ndarray or None: Boolean mask aligned with the original image.
        """

        mask = self[key]
        if mask is None:
            return None
        info = self.annotations.loc[str(key)]
        input_size = _vector(info["input_size_wh"], 2)
        if input_size is None or tuple(input_size.astype(int)) != (mask.shape[1], mask.shape[0]):
            raise ValueError(f"Mask grid and input_size_wh differ for {key}.")
        source_size = _vector(info["source_size_wh"], 2)
        if source_size is not None and tuple(source_size.astype(int)) != image_size:
            raise ValueError(f"Source image size {image_size} differs from published {tuple(source_size)} for {key}.")
        box = _vector(info["source_crop_xyxy"], 4)
        if box is None and info["source_transform"] == "resize_full_dataset_image":
            box = np.array([0, 0, *image_size])
        if box is None and info["source_transform"] == "source_bbox_crop_then_resize":
            box = _bbox_to_xyxy(bbox)
            if box is not None and not _same_shape(box, input_size):
                raise ValueError(f"Bounding box and mask shapes differ for {key}; cannot safely align this mask.")
        if box is None:
            raise ValueError(f"No source crop geometry for {key}; cannot safely align this mask.")
        x0, y0, x1, y1 = np.rint(box).astype(int)
        if x1 <= x0 or y1 <= y0:
            raise ValueError(f"Invalid source crop for {key}.")
        restored = np.asarray(Image.fromarray(mask).resize((x1 - x0, y1 - y0), Image.Resampling.NEAREST), dtype=bool)
        width, height = image_size
        left, top, right, bottom = max(0, x0), max(0, y0), min(width, x1), min(height, y1)
        if right <= left or bottom <= top:
            raise ValueError(f"Source crop does not overlap the image for {key}.")
        canvas = np.zeros((height, width), dtype=bool)
        canvas[top:bottom, left:right] = restored[top - y0 : bottom - y0, left - x0 : right - x0]
        return canvas


def _commits_path(repo_id: str) -> Path:
    """Path of the file with the commits, from which the folders of `repo_id` were downloaded."""
    repo_folder = repo_folder_name(repo_id=repo_id, repo_type="dataset")
    return Path(constants.HF_HUB_CACHE) / repo_folder / COMMITS_FILE


def _read_commits(repo_id: str) -> dict[str, str]:
    path = _commits_path(repo_id)
    if not path.exists():
        return {}
    with open(path, encoding="utf-8") as file:
        return json.load(file)


def _write_commits(repo_id: str, commits: dict[str, str]) -> None:
    path = _commits_path(repo_id)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_name(f"{path.name}.tmp")
    with open(tmp_path, "w", encoding="utf-8") as file:
        json.dump(commits, file, indent=2, sort_keys=True)
    tmp_path.replace(path)


def _path(value: str | Path) -> str:
    return posixpath.normpath(str(value).replace("\\", "/"))


def _vector(value: Sequence[float] | np.ndarray | str | None, length: int) -> np.ndarray | None:
    if value is None or value is pd.NA:
        return None
    if isinstance(value, str):
        value = json.loads(value)
    values = np.asarray(value, dtype=float)
    return values if values.shape == (length,) and np.isfinite(values).all() else None


def _bbox_to_xyxy(bbox: Sequence[float] | np.ndarray | str | None) -> np.ndarray | None:
    bbox = _vector(bbox, 4)
    if bbox is None:
        return None
    return np.array(xywh_to_xyxy(bbox))


def _same_shape(box: np.ndarray, size: np.ndarray, tolerance: float = 0.01) -> bool:
    box_width = box[2] - box[0]
    box_height = box[3] - box[1]
    if box_width <= 0 or box_height <= 0:
        return False
    expected_width = size[1] * box_width / box_height
    return abs(expected_width - size[0]) <= max(1, tolerance * size[0])


def _has_segmentation(value: Segmentation) -> bool:
    """Checks whether a segmentation annotation is available.

    Args:
        value: Segmentation annotation.

    Returns:
        bool: Whether the annotation contains segmentation data.
    """
    if value is None or value is pd.NA:
        return False
    if isinstance(value, str) and value.lstrip().startswith(("[", "{")):
        return _has_segmentation(parse_bbox_mask(value))
    if isinstance(value, np.ndarray):
        return bool(value.size)
    if isinstance(value, (list, tuple, dict, str, Path)):
        return bool(value)
    return bool(pd.notna(value))


def _decode_segmentation(
    segmentation: Segmentation, image_size: tuple[int, int], *, root: str | Path | None = None
) -> np.ndarray | None:
    """Decodes a segmentation annotation into a Boolean mask.

    Supports polygons, COCO RLE, mask images, and NumPy arrays.

    Args:
        segmentation: Segmentation annotation to decode.
        image_size (tuple): Image dimensions (width, height).
        root (str or Path, optional): Root directory for mask files.

    Returns:
        np.ndarray or None: Boolean mask aligned with the image,
            or None if no segmentation is available.
    """
    if not _has_segmentation(segmentation):
        return None
    if isinstance(segmentation, str) and segmentation.lstrip().startswith(("[", "{")):
        return _decode_segmentation(parse_bbox_mask(segmentation), image_size, root=root)
    width, height = image_size
    if isinstance(segmentation, (str, Path)):
        path = Path(root or ".") / segmentation
        with Image.open(path) as image:
            mask = np.array(ImageOps.exif_transpose(image))
        if mask.ndim == 3:
            mask = mask[:, :, 0]
    elif isinstance(segmentation, np.ndarray) and segmentation.ndim == 2:
        mask = segmentation
        if not np.isfinite(mask).all() or not np.isin(mask, [0, 1, 255]).all():
            raise ValueError("Original array masks must be binary (0/1 or 0/255).")
    elif isinstance(segmentation, dict):
        if tuple(segmentation.get("size", ())) != (height, width):
            raise ValueError("Original mask size differs from the source image size.")
        rle = segmentation
        if isinstance(rle.get("counts"), (list, np.ndarray)):
            rle = mask_utils.frPyObjects(rle, height, width)
        mask = mask_utils.decode(rle)
    elif isinstance(segmentation, (list, tuple, np.ndarray)):
        polygons = segmentation
        if np.isscalar(polygons[0]):
            polygons = [polygons]
        if any(len(polygon) < 6 or len(polygon) % 2 or not np.isfinite(polygon).all() for polygon in polygons):
            raise ValueError("Original polygons need at least three finite (x, y) points.")
        rles = mask_utils.frPyObjects([list(polygon) for polygon in polygons], height, width)
        mask = mask_utils.decode(mask_utils.merge(rles))
    else:
        raise ValueError("Unrecognized original segmentation; use polygons, COCO RLE, a mask path, or a 2-D array.")
    if mask.shape != (height, width):
        raise ValueError(f"Original mask shape {mask.shape} differs from source image shape {(height, width)}.")
    return mask.astype(bool)
