import argparse
import os

import matplotlib.pyplot as plt

from wildlife_datasets.datasets import names_all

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

datasets_by_name = {
    dataset_class.display_name(): dataset_class
    for dataset_class in names_all
    if dataset_class.summary["original_dataset"]
}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--root-data", default="/data/wildlife_datasets/data")
    parser.add_argument("--output", default="docs/images")
    parser.add_argument("--dataset", help="Only plot the grid of this dataset.")
    args = parser.parse_args()

    if args.dataset is None:
        names = list(datasets_by_name)
    elif args.dataset in datasets_by_name:
        names = [args.dataset]
    else:
        parser.error(f"Unknown or ignored dataset: {args.dataset}")

    os.makedirs(args.output, exist_ok=True)
    for name in names:
        dataset_class = datasets_by_name[name]
        view = views.get(name, "auto")
        rotate = name in rotate_datasets
        dataset = dataset_class(f"{args.root_data}/{name}", view=view)
        dataset.plot_grid(n_rows=2, n_cols=6, rotate=rotate)
        plt.savefig(f"{args.output}/grid_{name}.png", bbox_inches="tight", dpi=200)
