from pathlib import Path

import pandas as pd

from .datasets import WildlifeDataset
from .downloads import DownloadURL


class FinID20(DownloadURL, WildlifeDataset):
    """FinID-20 v2 fin crops, published splits, and optional full-scene paths."""

    summary = {
        "licenses": "Other",
        "licenses_url": "https://zenodo.org/records/16786268",
        "url": "https://zenodo.org/records/16786268",
        "publication_url": "https://www.sciencedirect.com/science/article/pii/S1574954125004054",
        "cite": "barnhill2025advances",
        "animals": {"killer whale"},
        "animals_simple": "whales",
        "real_animals": True,
        "original_dataset": True,
        "year": 2025,
        "reported_n_total": 500,
        "reported_n_individuals": 20,
        "wild": True,
        "cropped": True,
        "size": 1000,
        "description": (
            "FinID-20 is a dataset for identifying individual Bigg’s killer whales from dorsal-fin photographs. It includes 25 fin crops for each of 20 whales, along with the corresponding full-scene photographs and predefined training, validation, and test splits."
        ),
    }
    url = "https://zenodo.org/records/16786268/files/finId-20.zip?download=1"
    archive = "finId-20.zip"

    def create_catalogue(self) -> pd.DataFrame:
        root = Path(self.get_root())
        crop_dir = Path("cropped_images")
        records = []
        for crop, split in self._read_splits(root / crop_dir):
            scene = Path("Images") / f"{crop.stem.split('_', 2)[-1]}.JPG"
            records.append(
                {
                    "image_id": crop.stem,
                    "path": str(crop_dir / crop),
                    "identity": crop.parent.name,
                    "species": "killer whale",
                    "original_split": split,
                    "path_full": str(scene) if (root / scene).is_file() else None,
                }
            )
        return self.finalize_catalogue(pd.DataFrame.from_records(records))

    @staticmethod
    def _read_splits(crop_dir: Path) -> list[tuple[Path, str]]:
        entries = []
        for split in ("train", "val", "test"):
            manifest = pd.read_csv(crop_dir / f"{split}.csv", usecols=["Filepath"], dtype=str, keep_default_na=False)
            entries.extend((Path(filename.lstrip("/")), split) for filename in manifest["Filepath"])
        return entries
