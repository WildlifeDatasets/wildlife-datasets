from pathlib import Path

import pytest

DEFAULT_DATA_ROOT = "/data/wildlife_datasets/data"
DEFAULT_DOWNLOAD_ROOT = "/data/wildlife_datasets/data_test"
MARKER_DIRS = {
    "real_data": Path(__file__).parent / "real_data",
    "download": Path(__file__).parent / "download",
}


def pytest_configure(config: pytest.Config) -> None:
    config.addinivalue_line("markers", "real_data: loads real datasets from local data; run with -m real_data")
    config.addinivalue_line("markers", "download: downloads real datasets; run with -m download")


def pytest_collection_modifyitems(config: pytest.Config, items: list[pytest.Item]) -> None:
    for item in items:
        parents = Path(item.fspath).parents
        for marker, folder in MARKER_DIRS.items():
            if folder in parents:
                item.add_marker(getattr(pytest.mark, marker))


@pytest.fixture
def data_root(pytestconfig: pytest.Config) -> str:
    return pytestconfig.getoption("--data-root")


@pytest.fixture
def download_root(pytestconfig: pytest.Config) -> str:
    return pytestconfig.getoption("--download-root")


@pytest.fixture
def resume_download(pytestconfig: pytest.Config) -> bool:
    return pytestconfig.getoption("--resume-download")


@pytest.fixture
def load_keypoints(pytestconfig: pytest.Config) -> bool:
    return not pytestconfig.getoption("--no-load-keypoints")


def pytest_addoption(parser):
    parser.addoption(
        "--data-root",
        action="store",
        default=DEFAULT_DATA_ROOT,
        help="Root folder containing locally downloaded real datasets (used by real_data/test_real_datasets.py).",
    )
    parser.addoption(
        "--no-load-keypoints",
        action="store_true",
        default=False,
        help="Do not pass load_keypoints=True to datasets whose create_catalogue supports it "
        "(used by real_data/test_real_datasets.py). Keypoints loading can be slow for some datasets "
        "(e.g. CHIRP scans every keypoints.csv sidecar file), so this speeds up local runs.",
    )
    parser.addoption(
        "--download-root",
        action="store",
        default=DEFAULT_DOWNLOAD_ROOT,
        help="Root folder where datasets are freshly downloaded (used by download/test_download.py).",
    )
    parser.addoption(
        "--resume-download",
        action="store_true",
        default=False,
        help="Allow non-empty download folders from a previous run; already downloaded datasets are skipped "
        "(used by download/test_download.py).",
    )
