import os
import re
import shutil
import sys

import pandas as pd
from PIL import Image
from pillow_heif import register_heif_opener
from tqdm import tqdm

from wildlife_datasets.datasets.core.utils import find_images

register_heif_opener()

ROOT = "/data/wildlife_datasets/zakynthos"
CC_LICENSES = ["cc0", "cc-by", "cc-by-sa", "cc-by-nc", "cc-by-nc-sa", "cc-by-nc-nd", "cc-unknown"]
DOMAINS = {
    "beach": ("beach", None),
    "boat": ("boat", None),
    "underwater_KP": ("underwater", "KP"),
    "underwater_TB": ("underwater", "TB"),
    "undertwater_TB": ("underwater", "TB"),
    "undewater_TB": ("underwater", "TB"),
    "underwater_GS": ("underwater", "GS"),
}


def parse_date(folder: str) -> str | None:
    match = re.fullmatch(r"(\d{2})(\d{2})(\d{4})[a-z]?", folder)
    if match:
        day, month, year = match.groups()
        return f"{year}-{month}-{day}"
    match = re.fullmatch(r"XXXX(\d{4})[a-z]?", folder)
    if match:
        return match.group(1)
    return None


def load_domain_shift(root: str) -> pd.DataFrame:
    root_source = os.path.join(root, "domain_shift")
    files = find_images(root_source, img_extensions=(".jpg", ".jpeg", ".png", ".heic"))
    files = files[~files["file"].str.startswith(".")]

    records = []
    for folder, file in zip(files["path"], files["file"]):
        identity, domain_folder, *subfolders = folder.split(os.sep)
        subfolders = [re.sub(r"[^\x20-\x7e]", "", subfolder) for subfolder in subfolders]
        domain, photographer = DOMAINS[domain_folder]
        folder_out = os.path.join(identity, f"{domain}_{photographer}" if photographer else domain, *subfolders)
        file_out = re.sub(r"\.heic$", ".jpg", file, flags=re.IGNORECASE)
        records.append({
            "identity": identity,
            "path": os.path.join("images", "domain_shift", folder_out, file_out),
            "domain": domain,
            "photographer": photographer,
            "date": parse_date(subfolders[0]) if subfolders else None,
            "encounter_id": "domain_shift-" + folder_out.replace(os.sep, "-"),
            "license": "own",
            "path_original": os.path.join(root_source, folder, file),
        })
    df = pd.DataFrame(records)
    df["source"] = "domain_shift"
    return df


def load_citizen_science(root: str) -> pd.DataFrame:
    root_source = os.path.join(root, "citizen_science_zt")
    metadata = pd.read_csv(os.path.join(root_source, "metadata_original.csv"))
    seeings = pd.read_csv(os.path.join(root_source, "seeings.csv"))
    turtles = pd.read_csv(os.path.join(root_source, "turtles.csv"))
    consent = pd.read_excel(os.path.join(root_source, "consent.xlsx"), sheet_name="Responses")
    annotations = pd.read_csv(os.path.join(root_source, "annotations.csv"))
    with open(os.path.join(root_source, "emails.txt")) as file:
        excluded_emails = file.read().lower().split()

    consent = consent[consent["Response"] == "Agreed"]
    consent["email"] = consent["Email"].str.strip().str.lower()
    seeings["email"] = seeings["email_contact"].str.strip().str.lower()
    seeings = seeings[~seeings["email"].isin(excluded_emails)]
    seeings = seeings.merge(consent, on="email")
    seeings = seeings.rename(columns={"id": "seeing_id"})
    turtles = turtles.rename(columns={"id": "turtle_id"})

    metadata = metadata.merge(seeings, on="seeing_id")
    metadata = metadata.merge(turtles, on="turtle_id")
    metadata = metadata.merge(annotations, on="path", how="left", validate="one_to_one")
    missing = metadata["domain"].isna()
    if missing.any():
        print(f"Warning: {missing.sum()} citizen science photos are missing in annotations.csv")
    metadata = metadata[metadata["domain"] != "beach"]

    df = pd.DataFrame({
        "identity": metadata["code"],
        "path": "images/citizen_science/" + metadata["path"],
        "domain": metadata["domain"],
        "date": metadata["seeing_at"].str[:10],
        "encounter_id": "citizen_science-" + metadata["seeing_id"].astype(int).astype(str),
        "license": metadata["Consent Version"],
        "path_original": root_source + "/images/" + metadata["path"],
    })
    df["source"] = "citizen_science"
    return df


def load_public(root: str, source: str, date_column: str) -> pd.DataFrame:
    root_source = os.path.join(root, "citizen_science_public", source)
    metadata = pd.read_csv(os.path.join(root_source, "metadata_labelled.csv"), dtype={"photo_id": str})
    if source == "inaturalist":
        automatic = pd.read_csv(os.path.join(root_source, "metadata.csv"), dtype={"photo_id": str})
        metadata = metadata.merge(automatic[["photo_id", "photo_license", "photo_attribution"]], on="photo_id")
        attribution = metadata["photo_attribution"]
    else:
        attribution = metadata["permalink"]

    known = metadata["identity_label"].notna() & (metadata["identity_label"] != "TODO") & ~metadata["identity_label"].str.contains("/", na=False)
    licensed = metadata["photo_license"].isin(CC_LICENSES)
    metadata = metadata[known & licensed]
    location = metadata["location"].str.strip("[]").str.split(",", expand=True).astype(float)

    df = pd.DataFrame({
        "identity": metadata["identity_label"],
        "path": "images/" + source + "/" + metadata["file_name"].str.replace("images/", ""),
        "domain": metadata["domain"],
        "date": metadata[date_column].str[:10],
        "encounter_id": source + "-" + metadata["observation_id"].astype(str),
        "latitude": location[0],
        "longitude": location[1],
        "license": metadata["photo_license"],
        "attribution": attribution[metadata.index],
        "comments": metadata["comments"],
        "path_original": root_source + "/" + metadata["file_name"],
    })
    df["source"] = source
    return df


def copy_image(path_in: str, path_out: str) -> None:
    os.makedirs(os.path.dirname(path_out), exist_ok=True)
    if path_in.lower().endswith(".heic"):
        img = Image.open(path_in)
        exif = img.info.get("exif", b"")
        img.convert("RGB").save(path_out, quality=95, exif=exif)
    else:
        shutil.copy2(path_in, path_out)


def main(root: str, root_out: str) -> None:
    metadata = pd.concat([
        load_domain_shift(root),
        load_citizen_science(root),
        load_public(root, "inaturalist", "observed_on"),
        load_public(root, "observation", "date"),
    ], ignore_index=True)

    assert metadata["path"].is_unique
    missing = metadata.loc[~metadata["path_original"].map(os.path.exists), "path_original"]
    assert missing.empty, f"Missing source files: {missing.tolist()[:10]}"

    for path_in, path in tqdm(zip(metadata["path_original"], metadata["path"]), total=len(metadata)):
        path_out = os.path.join(root_out, path)
        if not os.path.exists(path_out):
            copy_image(path_in, path_out)

    metadata = metadata.drop(columns=["path_original"])
    metadata.to_csv(os.path.join(root_out, "metadata.csv"), index=False)
    print(metadata.groupby("source").agg(images=("path", "size"), encounters=("encounter_id", "nunique"), identities=("identity", "nunique")))


if __name__ == "__main__":
    if len(sys.argv) > 1:
        root_out = sys.argv[1]
    else:
        root_out = os.path.join(ROOT, "dataset")
    main(ROOT, root_out)
