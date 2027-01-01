from __future__ import annotations

import logging
import os
import re
import unicodedata
from collections.abc import Callable, Sequence
from typing import TYPE_CHECKING, cast

import numpy as np
import pandas as pd
import requests
from tqdm import tqdm

from ..detection import load_segmentation as utils_load_segmentation
from .core.downloads import DownloadPrivate
from .core.general import Dataset_Metadata
from .core.utils import strip_suffixes
from .core.wildlife_dataset import WildlifeDataset, utils

if TYPE_CHECKING:
    from docx.text.paragraph import Paragraph

logger = logging.getLogger(__name__)

identity_replace = {
    "": np.nan,
    "l": "unknown",
    "r": "unknown",
    "42016 ni ei ni": "4-2016 ni ei ni",
    "72016 ni ei baby": "7-2016 ni ei baby",
    "112016 ni baby barn r": "11-2016 ni baby barn",
    "1noid": "unknown",
    "2noid": "unknown",
    "_amal kabir": "amal kabir",
    "anette": "annette",
    "annvd": "unknown",
    "arf": "unknown",
    "asunk1": "mara",
    "asunk2": "enea",
    "asunk5": "fame",
    "asukn8": "asunk8",
    "barney": "rileside",
    "carn ei1": "carn1 ei",
    "dabb1 ei": "cassiopea",
    "dabb3": "dabb3 ei",
    "dabb3ei": "dabb3 ei",
    "dabb6ei": "momo",
    "dabb6 ei": "momo",
    "elph2": "elph2 ei",
    "elph3 ei": "jamal",
    "egunk3": "zakaria",
    "egunk8": "tsunami",
    "egunk10": "alice",
    "end june gerryandwout van koot-r 2": "unknown",
    "female no id": "unknown",
    "franncina": "francina",
    "gt-0006 karen": "karen",
    "halhala1": "halhala 1",
    "her1 ei": "boma",
    "her2": "her2 ei",
    "her2ei": "her2 ei",
    "her3": "her4 ei",
    "her3ei": "her4 ei",
    "her3 ei": "her4 ei",
    "her4": "her4 ei",
    "her4ei": "her4 ei",
    "her5ei": "her5 ei",
    "her6ei": "her6 ei",
    "her8": "her8 ei",
    "her9 ei": "luna",
    "her hunk1": "hunk1",
    "her hunk2": "ansofie",
    "her hunk6": "hunk6",
    "her hunk10": "layali",
    "hunk11": "niko",
    "hunk14": "chris",
    "hunk15": "pearl",
    "hunk16": "norman",
    "hunk17": "christopher columbus",
    "img": "unknown",
    "inbound1434235978309711639": "unknown",
    "inbound2545461428103863063": "unknown",
    "inbound2900475970750989766": "unknown",
    "inbound4209230724466990989": "unknown",
    "injured": "unknown",
    "juve maxim": "maxim",
    "kriya": "krilya",
    "ladilsav": "ladislav",
    "maas": "maas ei 1",
    "maas el1": "maas ei 1",
    "maasei 1": "maas ei 1",
    "magherita": "margherita",
    "no": "unknown",
    "nosureidher3ei": "unknown",
    "petra-3": "petra",
    "perolaf": "per-olaf",
    "per olaf": "per-olaf",
    "red sea scuba diving - green turtle": "unknown",
    "rhan": "rhian",
    "saskia": "saskia ch",
    "sata1ei": "sata1 ei",
    "shab 1": "shab1 ei",
    "tondoba": "louisa",
    "tond1ei": "tond1 ei",
    "tond2ei": "tond2 ei",
    "toro": "toro1 ei",
    "toro1": "toro1 ei",
    "unk1": "phealyn",
    "unk2": "sebastian",
    "unk3": "didier",
    "unk5": "petra",
    "unk7": "jan",
    "unk8": "sascha",
    "unk10": "lin",
    "unk14": "maxim",
    "unk15": "kariman",
    "unk16": "andrea",
    "unk19": "altea",
    "unk20": "platon",
    "unk21": "ruud",
    "unk24": "karim",
    "unk27": "honey",
    "unk30": "carmen",
    "unk31": "lisa",
    "unk34": "manu",
    "unkei": "unknown",
    "wdla1": "wdla1 ei",
}


def get_encounter_name(x: str) -> str | None:
    i = x.lower().rfind("sighting")
    if i == -1:
        return None
    i = x.find(os.path.sep, i)
    if i == -1:
        return x
    else:
        return x[:i]


def merge_codes(df: pd.DataFrame, index, individuals: list[str]) -> list[str]:
    xs = []
    for name in df["file"]:
        x = code_to_info(name, individuals)[index]
        xs.append(x)
    return list(pd.Series(xs).dropna().unique())


def get_code(xs: Sequence[str], name: str = "variables") -> str | None:
    xs = list(xs)
    for y in ["", "unknown"]:
        if len(xs) > 1 and y in xs:
            xs.remove(y)
    if len(xs) >= 1:
        return xs[0]
    else:
        return None


transliterate_extra = {
    "ł": "l",
    "Ł": "L",
    "ø": "o",
    "Ø": "O",
    "đ": "d",
    "Đ": "D",
    "þ": "th",
    "Þ": "Th",
    "ð": "d",
    "Ð": "D",
    "ß": "ss",
    "æ": "ae",
    "Æ": "AE",
    "œ": "oe",
    "Œ": "OE",
}


def transliterate(x: str) -> str:
    for char, replacement in transliterate_extra.items():
        x = x.replace(char, replacement)
    x = unicodedata.normalize("NFKD", x)
    # Accents and invisible format characters are expected to be dropped
    base_chars = "".join(c for c in x if not unicodedata.combining(c) and unicodedata.category(c) != "Cf")
    try:
        base_chars.encode("ascii")
    except UnicodeEncodeError:
        logger.warning("Characters dropped during transliteration of %r", x)
    return x.encode("ascii", "ignore").decode("ascii")


def fix_identity(x: str | None, individuals: list[str]) -> str | None:
    if pd.isnull(x):
        return x
    x = transliterate(x.strip().lower())
    if x.startswith("no id") or x.startswith("noid"):
        return "unknown"

    ys = [
        x,
        " ".join(x.split(" ")[:2]),
        " ".join(x.split(" ")[:-1]),
        x.split(" ")[0],
        x.split("-")[0],
        "-".join(x.split("-")[:-1]),
        ".".join(x.split(".")[:-1]),
        x.split("_")[0],
    ]
    for y in ys:
        if y in individuals:
            return y
        for str1, str2 in identity_replace.items():
            if y == str1 and (str2 == "unknown" or str2 in individuals):
                return str2

    return x


def is_int(x) -> bool:
    try:
        return int(x) == float(x)
    except (TypeError, ValueError):
        return False


def code_to_info(x: str, individuals: list[str]) -> tuple[str | None, ...]:
    codes_morning = ["am", "am1"]
    codes_afternoon = ["pm"]
    codes_time = codes_morning + codes_afternoon

    x = os.path.splitext(x)[0]
    x = x.lower()
    x_split = x.split("_")
    if len(x_split) >= 10:
        identity = x_split[0].strip()
        orientation = x_split[1]
        leader = x_split[2]

        # Extract date
        date_year = x_split[3]
        date_month = x_split[4]
        date_day = x_split[5]
        date = None
        if is_int(date_year) and is_int(date_month) and is_int(date_day):
            date_year = int(date_year)
            date_month = int(date_month)
            date_day = int(date_day)
            if int(date_year) >= 2000 and (1 <= int(date_month) <= 12) and (1 <= int(date_day) <= 31):
                date = f"{date_year:04d}-{date_month:02d}-{date_day:02d}"

        # Extract place
        if x_split[6].strip() in codes_time:
            i_place, i_noon, i_hour = 8, 6, 7
        elif x_split[8].strip() in codes_time:
            i_place, i_noon, i_hour = 6, 8, 7
        else:
            i_place, i_noon, i_hour = 6, 7, 8
        place = x_split[i_place]

        # Extract hour
        hour = None
        if x_split[i_noon].strip() in codes_morning:
            hour_candidate = x_split[i_hour].split(".")[0]
            if is_int(hour_candidate):
                hour = np.mod(int(hour_candidate), 12)
        elif x_split[i_noon].strip() in codes_afternoon:
            hour_candidate = x_split[i_hour]
            if is_int(hour_candidate):
                hour = 12 + np.mod(int(hour_candidate), 12)

        # Extract author
        author = x_split[9]
        for x in ["-", "(", "."]:
            author = author.split(x)[0]
        author = re.sub(r"\d+$", "", author).strip()
    elif len(x_split) >= 5:
        identity = x_split[0].strip()
        orientation, leader, date, place, hour, author = None, None, None, None, None, None
    else:
        identity, orientation, leader, date, place, hour, author = (
            None,
            None,
            None,
            None,
            None,
            None,
            None,
        )
    identity = fix_identity(identity, individuals)
    return identity, orientation, leader, date, place, hour, author


def info_to_code(
    identity: str, orientation: str, leader: str, date: str, place: str, hour: int | None = None, author: str = ""
) -> str:
    if pd.isnull(date):
        year, month, day = "", "", ""
    else:
        date_split = str(date).split("-")
        year = date_split[0]
        month = date_split[1]
        day = date_split[2]
    if pd.isnull(hour):
        hour1 = ""
        hour2 = ""
    else:
        if hour < 12:
            hour1 = "AM"
            hour2 = int(hour)
        else:
            hour1 = "PM"
            hour2 = int(hour) - 12
    code1 = f"{identity}_{orientation}_{leader}_{year}_{month}_{day}_{place}_{hour1}_{hour2}".upper()
    code2 = author.title()
    return f"{code1}_{code2}"


class TurtlewatchEgypt_Base(DownloadPrivate, WildlifeDataset):
    def __init__(self, *args, check_file_names: bool = False, **kwargs) -> None:
        # Image file names in this dataset contain non-ISO-8859-1 characters
        super().__init__(*args, check_file_names=check_file_names, **kwargs)

    def extract_info(self, i: int) -> tuple[str | None, ...]:
        path = self.df.at[i, "path"]
        if not isinstance(path, str):
            raise TypeError(f"Expected a str path, got {type(path)}.")
        return code_to_info(path.split(os.path.sep)[-1], self.individuals)

    def extract_code(self, i: int) -> str:
        df_row = self.df.iloc[i]
        identity = df_row["identity"]
        orientation = df_row["label"]
        leader = df_row["leader"]
        date = df_row["date"]
        place = df_row["place"] if not pd.isnull(df_row["place"]) else ""
        hour = df_row["hour"]
        author = df_row["author"] if not pd.isnull(df_row["author"]) else ""
        return info_to_code(identity, orientation, leader, date, place, hour=hour, author=author)

    def load_individuals(self, file_name: str | None = None) -> None:
        if file_name is None:
            file_name = f"{os.path.dirname(os.path.abspath(__file__))}/individuals.csv"
        if not os.path.exists(file_name):
            raise ValueError(f"File does not exist: {file_name}")
        data = pd.read_csv(file_name)
        individuals = data["Common_name"].to_numpy()
        individuals = [x.lower().strip() for x in individuals]
        individuals_fixed = [fix_identity(x.lower(), individuals) for x in individuals]
        species = data["Species"].to_numpy()
        species = [x.lower().strip() for x in species]
        individuals = [strip_suffixes(x, [" C", " (DEAD)"]) for x in individuals]
        self.individuals_to_species = {x: y for x, y in zip(individuals_fixed, species)}
        self.individuals = [transliterate(x) for x in individuals]


class TurtlewatchEgypt_Master(TurtlewatchEgypt_Base):
    def create_catalogue(self, load_segmentation: bool = False, file_name: str | None = None) -> pd.DataFrame:
        """
        Create the catalogue DataFrame for the TurtlewatchEgypt_Master dataset.

        With `load_segmentation=True`, there is one row per detection and `image_id` gets a suffix.

        Returns:
            pd.DataFrame: A dataframe containing one row per image.
            The dataframe includes columns:

                - image_id (str): Unique image identifier.
                - identity (str): Individual identity label.
                - path (str): Relative path to the image file.
                - species (str): Species of the individual.
                - date (str): Capture date parsed from the file name.
                - orientation (str): Orientation code parsed from the file name (l, r, b, c, t, alf, arf, rlf or rrf).
                - bbox (list[float]): Bounding box, only with `load_segmentation=True`.
                - segmentation (dict): Segmentation mask in the RLE format, only with `load_segmentation=True`.
        """
        root = self.get_root()
        self.load_individuals(file_name=file_name)
        data = utils.find_images(root)

        # Get identity
        data["identity"] = data["file"].apply(lambda x: fix_identity(x.lower(), self.individuals))
        data["species"] = data["identity"].apply(lambda x: self.individuals_to_species.get(x, np.nan))

        # Get orientation
        data["date"] = data["file"].apply(lambda x: code_to_info(os.path.basename(x), self.individuals)[3])
        orientation = data["file"].apply(lambda x: code_to_info(os.path.basename(x), self.individuals)[1])
        idx = orientation.isnull()
        orientation[idx] = data.loc[idx, "file"].apply(lambda x: os.path.basename(x).split(".")[-2][-2:])
        orientation = orientation.apply(lambda x: x.strip().lower())
        orientation = orientation.apply(
            lambda x: x if x in ["l", "r", "b", "c", "t", "alf", "arf", "rlf", "rrf"] else None
        )
        data["orientation"] = orientation

        # Add path and corresponding image_id
        data["path"] = data["path"] + os.path.sep + data["file"]
        data["image_id"] = utils.get_persistent_id(data["path"])

        # Finalize the dataframe
        data = data.drop("file", axis=1)
        if load_segmentation:
            data = utils_load_segmentation(data, os.path.join(root, "segmentation.csv"))
        return self.finalize_catalogue(data)


class TurtlewatchEgypt_New(TurtlewatchEgypt_Base):
    def create_catalogue(self, load_segmentation: bool = False, file_name: str | None = None) -> pd.DataFrame:
        """
        Create the catalogue DataFrame for the TurtlewatchEgypt_New dataset.

        With `load_segmentation=True`, there is one row per detection and `image_id` gets a suffix.

        Returns:
            pd.DataFrame: A dataframe containing one row per image.
            The dataframe includes columns:

                - image_id (str): Unique image identifier.
                - identity (str): Individual identity label.
                - path (str): Relative path to the image file.
                - encounter_id (int): Identifier of an encounter (sighting).
                - leader (str): Leader code parsed from the file names.
                - place (str): Place parsed from the file names.
                - author (str): Author parsed from the file names.
                - date (str): Capture date parsed from the file names.
                - hour (float): Hour of the capture (0-23) parsed from the file names.
                - species (str): Species of the individual.
                - bbox (list[float]): Bounding box, only with `load_segmentation=True`.
                - segmentation (dict): Segmentation mask in the RLE format, only with `load_segmentation=True`.
        """

        root = self.get_root()
        self.load_individuals(file_name=file_name)
        data = utils.find_images(root)

        # Ignoring data starting with '.'
        mask = data["file"].str.startswith(".")
        data = data[~mask]

        # Get full file names
        data["path_full"] = data["path"] + os.path.sep + data["file"]

        # Adding artificial encounters
        data["encounter_name"] = data["path_full"].apply(lambda x: get_encounter_name(x))
        idx = data["encounter_name"].isnull()
        if sum(idx) > 0:
            for folder, df_folder in data[idx].groupby("path"):
                if not isinstance(folder, str):
                    raise TypeError(f"Expected a str folder name, got {type(folder)}.")
                data.loc[df_folder.index, "encounter_name"] = folder.lower()

        # Sort data
        data = data.sort_values("encounter_name")
        data = data.reset_index(drop=True)

        # Get encounter_id
        data["encounter_id"] = (data["encounter_name"] != data["encounter_name"].shift()).cumsum()
        if data["encounter_id"].nunique() != data["encounter_name"].nunique():
            raise ValueError("encounter_id and encounter_name do not correspond to the same grouping.")

        # Preallocate columns to be able to handle strings and nans without warnings
        data["identity"] = pd.Series([None] * len(data), dtype="object")
        data["leader"] = pd.Series([None] * len(data), dtype="object")
        data["place"] = pd.Series([None] * len(data), dtype="object")
        data["author"] = pd.Series([None] * len(data), dtype="object")
        data["date"] = pd.Series([None] * len(data), dtype="object")

        for _, df_encounter in data.groupby("encounter_id"):
            # Extract information from code
            identities = merge_codes(df_encounter, 0, self.individuals)
            leaders = merge_codes(df_encounter, 2, self.individuals)
            dates = merge_codes(df_encounter, 3, self.individuals)
            places = merge_codes(df_encounter, 4, self.individuals)
            hours = merge_codes(df_encounter, 5, self.individuals)
            authors = merge_codes(df_encounter, 6, self.individuals)
            # Add individuals if empty
            if len(identities) == 0:
                for name in df_encounter["path"]:
                    for name_split1 in name.split(os.path.sep):
                        name_split2 = name_split1.lower().split(" ")
                        if name_split2[0] == "sighting" and len(name_split2) >= 3:
                            identities.append(name_split2[2])
                identities = pd.Series(identities).dropna().unique().tolist()
            # Save codes
            data.loc[df_encounter.index, "identity"] = get_code(identities, name="identities")
            data.loc[df_encounter.index, "leader"] = get_code(leaders, name="leaders")
            data.loc[df_encounter.index, "place"] = get_code(places, name="places")
            data.loc[df_encounter.index, "hour"] = get_code(hours, name="hours")
            data.loc[df_encounter.index, "author"] = get_code(authors, name="authors")
            data.loc[df_encounter.index, "date"] = get_code(dates, name="dates")

        # Add species
        data["species"] = data["identity"].apply(lambda x: self.individuals_to_species.get(x, np.nan))

        # Fix the column names
        data = data.reset_index(drop=True)
        data = data.drop(["path", "file", "encounter_name"], axis=1)
        data = data.rename({"path_full": "path"}, axis=1)

        # Fix unknown individuals
        data.loc[data["identity"].isnull(), "identity"] = "unknown"

        # Add persistent image_id
        data["image_id"] = utils.get_persistent_id(data["path"])

        # Load segmentation
        if load_segmentation:
            data = utils_load_segmentation(data, os.path.join(root, "segmentation.csv"))
        return self.finalize_catalogue(data)


############################################
# Functions related to downloads
############################################


class TurtlewatchEgypt_Citizen(Dataset_Metadata):
    download_mode = "private"

    def __init__(self, *args, load_segmentation: bool = False, **kwargs) -> None:
        self.load_segmentation = load_segmentation
        super().__init__(*args, **kwargs)

    def modify_metadata(self, metadata: pd.DataFrame) -> pd.DataFrame:
        if self.load_segmentation:
            file_name = os.path.join(self.get_root(), "segmentation.csv")
            metadata = utils_load_segmentation(metadata, file_name)
        return metadata

    @classmethod
    def _download(cls, data: pd.DataFrame, transform: Callable[[pd.DataFrame], pd.DataFrame] | None = None) -> None:
        img_extensions = (".jpg", ".jpeg", ".png", ".gif", ".webp", ".tiff", ".raw")

        # Transform the data into the required form
        data = load_citizen_data(data)
        if transform is not None:
            data = transform(data)

        # Go through the rows and download data
        metadata = pd.DataFrame()
        for encounter, (_, d) in tqdm(enumerate(data.iterrows()), total=len(data)):
            urls = d["Upload File 731"].split(",")
            folder = d["folder"]
            sighting = d["sighting"]
            folder_full = os.path.join(folder, f"SIGHTING #{sighting}")

            save_paths = download_files(urls, folder_full)
            save_paths = [os.path.relpath(p, ".") for p in save_paths]
            save_paths_images = [x for x in save_paths if x.lower().endswith(img_extensions)]
            for x in set(save_paths).difference(set(save_paths_images)):
                logger.warning(f"File non-image: {x}")

            create_info(d, folder_full)

            metadata_part = {
                "path": save_paths_images,
                "identity": "unknown",
                "encounter_id": encounter,
            }
            metadata = pd.concat((metadata, pd.DataFrame(metadata_part)))

        # Assign image_id
        metadata = metadata.reset_index(drop=True)
        metadata["image_id"] = utils.get_persistent_id(metadata["path"])
        metadata.to_csv("metadata.csv", index=False)

    @classmethod
    def _extract(cls, **kwargs) -> None:
        pass


def load_citizen_data(data: pd.DataFrame) -> pd.DataFrame:
    # Convert dates
    data["submit_time"] = pd.to_datetime(data["Date"])

    # Merge multiple date options
    data["year"] = data["submit_time"].dt.year
    data["month"] = data["submit_time"].dt.month
    data["day"] = data["submit_time"].dt.day

    # Merge multiple author and emails options
    data["author"] = data["NOME"].fillna("unknown")
    data["email"] = data["EMAIL"]

    # Get folder and sightings
    data["folder"] = [get_folder(d) for _, d in data.iterrows()]
    data["sighting"] = data.groupby("folder").cumcount() + 1

    return data


def get_folder(d: pd.Series) -> str:
    folder1 = d["year"]
    folder2 = f"{d['month']:02d}"
    folder3 = d["author"]
    return f"{folder1}/{folder2}/{folder3}"


def download_files(urls: list[str], download_folder: str) -> list[str]:
    os.makedirs(download_folder, exist_ok=True)

    save_paths = []
    for url in urls:
        url = url.strip()
        file_name = url.split("/")[-1]
        save_path = os.path.join(download_folder, file_name)
        save_paths.append(save_path)
        if os.path.exists(save_path):
            continue
        try:
            response = requests.get(url, timeout=20)
            if response.status_code == 200:
                with open(save_path, "wb") as f:
                    f.write(response.content)
            else:
                logger.warning(f"Failed: {url}")
        except Exception as e:
            logger.warning(f"Error downloading {url}: {e}")
    return save_paths


def add_run_break(p: Paragraph, text1: str, text2: str | None = None) -> None:
    if not pd.isnull(text2):
        r = p.add_run(f"{text1}: {text2}")
    elif text1 != "":
        r = p.add_run(f"{text1}:")
    else:
        r = p.add_run("")
    r.add_break()


def create_info(d: pd.Series, save_folder: str) -> None:
    try:
        from docx import Document
        from docx.shared import Pt
        from docx.styles.style import ParagraphStyle
    except ImportError as e:
        raise ImportError(
            "Downloading TurtlewatchEgypt_Citizen requires python-docx. "
            "Install it via: pip install wildlife_datasets[full]"
        ) from e

    doc = Document()
    style = doc.styles["Normal"]
    style = cast(ParagraphStyle, style)

    font = style.font
    font.name = "Arial"
    font.size = Pt(11)

    p = doc.add_paragraph()
    add_run_break(p, "REQUIRED DATA")
    add_run_break(p, "From", d["email"])
    add_run_break(p, "Photographer", d["author"])
    add_run_break(p, "Date submitted", d["submit_time"])
    add_run_break(p, "Date observed", d["Date 227"])
    add_run_break(p, "Town", d["Town 785"])
    add_run_break(p, "Location", d["Location 785"])
    add_run_break(p, "")
    add_run_break(p, "OPTIONAL DATA")
    add_run_break(p, "Dive centre/independent", d["Dive 785"])
    add_run_break(p, "Time", d["Time 299"])
    add_run_break(p, "Depth", d["Depth 364"])
    add_run_break(p, "Temperature", d["Degrees 364"])
    add_run_break(p, "Activity", d["Radio 602"])
    add_run_break(p, "Species", d["Species 954"])
    add_run_break(p, "Size", d["Size 648"])
    add_run_break(p, "Sex", d["Sex 786"])
    add_run_break(p, "Comments", d["Textarea 268"])
    if d["Acceptance 359"] == 1:
        add_run_break(p, "")
        add_run_break(p, "DATA TREATMENT")
        add_run_break(
            p,
            "I allow TurtleWatch Egypt 2.0 to use my digital contents (photos and videos) and the data entered in this form for didactic, educational and scientific use",
            "Yes",
        )
        add_run_break(p, "")
        add_run_break(
            p,
            "I allow TurtleWatch Egypt 2.0 to use my digital contents (photos and videos) and the data entered in this form for marketing and advertising use (social media, magazines, ..)",
            "Yes",
        )
        add_run_break(p, "")
        add_run_break(p, "Accettato", "I authorize the treatment and management of personal data.")

    doc.save(f"{save_folder}/info.docx")
