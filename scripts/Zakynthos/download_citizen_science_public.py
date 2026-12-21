import os
import sys

import pandas as pd

from wildlife_datasets.datasets import DownloadINaturalist, DownloadObservationOrg

BBOX = (37.6, 20.55, 38.0, 21.05)


class ZakynthosINaturalist(DownloadINaturalist):
    query_params = {
        "taxon_id": 39665,
        "swlat": BBOX[0],
        "swlng": BBOX[1],
        "nelat": BBOX[2],
        "nelng": BBOX[3],
        "photos": True,
        "verifiable": "any",
        "obscured": True,
    }
    per_page = 200
    metadata_fields = ("species_guess", "observed_on", "location")


class ZakynthosObservationOrg(DownloadObservationOrg):
    species_id = 80196
    query_params = {"country": "GR"}
    bbox = BBOX
    metadata_fields = ("date", "validation_status", "permalink")


def main(root: str) -> None:
    downloads = [
        (ZakynthosINaturalist, "inaturalist"),
        (ZakynthosObservationOrg, "observation"),
    ]
    for cls, folder in downloads:
        path = os.path.join(root, folder)
        os.makedirs(path, exist_ok=True)
        os.chdir(path)
        cls._download()
        df = pd.read_csv("metadata.csv")
        print(cls.__name__, "photos:", len(df), "observations:", df["observation_id"].nunique())


if __name__ == "__main__":
    if len(sys.argv) > 1:
        root = sys.argv[1]
    else:
        root = "/data/wildlife_datasets/zakynthos/citizen_science_public"
    main(root)
