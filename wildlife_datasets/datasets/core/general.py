import os

import pandas as pd

from .utils import find_images, get_persistent_id
from .wildlife_dataset import WildlifeDataset


class Dataset_Folder(WildlifeDataset):
    def create_catalogue(self) -> pd.DataFrame:
        """
        Create the catalogue DataFrame from all images found in the root folder.

        Returns:
            pd.DataFrame: A dataframe containing one row per image.
            The dataframe includes columns (more may be added by `modify_metadata`):

                - image_id (str): Unique image identifier derived from the path.
                - identity (str): Identity label, always unknown.
                - path (str): Relative path to the image file.
        """
        root = self.get_root()
        data = find_images(root)
        df = pd.DataFrame({"identity": len(data) * ["unknown"], "path": data["path"] + os.path.sep + data["file"]})
        df["image_id"] = get_persistent_id(df["path"])
        df = self.modify_metadata(df)
        return self.finalize_catalogue(df)

    def modify_metadata(self, df: pd.DataFrame) -> pd.DataFrame:
        return df


class Dataset_FolderStructured(WildlifeDataset):
    def create_catalogue(self, levels: tuple[str | None, ...] = ("identity",)) -> pd.DataFrame:
        """
        Create the catalogue DataFrame from images in a structured folder hierarchy.

        Args:
            levels (tuple[str | None, ...]): Column name for each folder level.
                Levels with None are ignored.

        Returns:
            pd.DataFrame: A dataframe containing one row per image.
            The dataframe includes columns (more may be added by `modify_metadata`):

                - image_id (str): Unique image identifier derived from the path.
                - identity (str): Identity label taken from the folder name, or unknown when no level is named identity.
                - path (str): Relative path to the image file.
                - <level> (str): One column per non-None entry of `levels` with the corresponding folder name.
        """
        root = self.get_root()
        data = find_images(root)
        folders = data["path"].str.split(os.path.sep, expand=True)
        depth = folders.notna().sum(axis=1).where(data["path"] != ".", 0)
        wrong_depth = depth != len(levels)
        if wrong_depth.any():
            examples = (data["path"][wrong_depth] + os.path.sep + data["file"][wrong_depth]).head(3).tolist()
            raise ValueError(
                f"Images must be exactly {len(levels)} folder(s) deep to match levels {levels}, e.g. {examples}"
            )

        df = pd.DataFrame({"path": data["path"] + os.path.sep + data["file"]})
        for i, level in enumerate(levels):
            if level is not None:
                df[level] = folders[i]
        if "identity" not in df.columns:
            df["identity"] = "unknown"
        df["image_id"] = get_persistent_id(df["path"])
        df = self.modify_metadata(df)
        return self.finalize_catalogue(df)

    def modify_metadata(self, df: pd.DataFrame) -> pd.DataFrame:
        return df


class Dataset_Metadata(WildlifeDataset):
    def create_catalogue(self, file_name: str = "metadata.csv") -> pd.DataFrame:
        """
        Create the catalogue DataFrame from a CSV metadata file in the root folder.

        Args:
            file_name (str): Name of the CSV file with metadata.

        Returns:
            pd.DataFrame: A dataframe containing one row per row of the CSV file.
            The columns are taken from the CSV file (after `modify_metadata`)
            and must include:

                - image_id: Unique image identifier.
                - identity: Individual identity label.
                - path: Relative path to the image file.
        """

        root = self.get_root()
        metadata = pd.read_csv(os.path.join(root, file_name))
        metadata = self.modify_metadata(metadata)
        return self.finalize_catalogue(metadata)

    def modify_metadata(self, metadata: pd.DataFrame) -> pd.DataFrame:
        return metadata
