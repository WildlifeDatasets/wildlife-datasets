import os

import matplotlib.pyplot as plt

from wildlife_datasets.datasets import names_all

root = "/data/wildlife_datasets/data"
root_figures = "figures"
os.makedirs(root_figures, exist_ok=True)
views = {
    "FriesianCattle2015": "crop_black",
    "PrimFace": "crop_white",
}
rotate_datasets = [
    "AerialCattle2017",
    "BelugaID",
    "BirdIndividualID",
    "Chicks4FreeID",
    "GCN_ID",
    "OpenCows2020",
    "SeaStarReID2023",
    "ZindiTurtleRecall",
]

for dataset_class in names_all:
    if not dataset_class.summary["original_dataset"]:
        continue
    name = dataset_class.display_name()
    view = views.get(name, "auto")
    rotate = name in rotate_datasets
    dataset = dataset_class(f"{root}/{name}", view=view)
    dataset.plot_grid(n_rows=2, n_cols=6, rotate=rotate)
    plt.savefig(f"{root_figures}/grid_{name}.png", bbox_inches="tight", dpi=200)
