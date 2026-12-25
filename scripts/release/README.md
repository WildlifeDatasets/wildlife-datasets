# Release

Scripts that create the assets used in the documentation. Run them before a release or after adding a dataset.

- `metadata.py`: creates `docs/csv/metadata.csv`, which lists for each dataset the fraction of images with a non-missing value in each optional column (bounding boxes, segmentation, dates, keypoints, ...). The table is shown on the [metadata page](../../docs/metadata.md) and its `date` column is used in the [summary table](../../docs/summary.md). Without `--dataset`, all datasets are loaded and the table is created from scratch. With `--dataset`, only the row of the given dataset is added or replaced.
- `plot_grid.py`: saves a grid of sample images for each dataset into `docs/images/grid_{name}.png`. The grids are shown on the dataset pages of the documentation. Compilations of other datasets (`original_dataset=False` in the summary) are skipped. Without `--dataset`, grids of all datasets are created. With `--dataset`, only the grid of the given dataset is created.
- `plot_docs.py`: saves the figures used on the pages about views, masks, keypoints and splits into `docs/images/`. It also exports one NyalaData image with its mask into `docs/images/NyalaData/` and its metadata into `docs/csv/NyalaData.csv`, which the masks page uses to run its code, and its inpainted background into `docs/images/inpainting.jpg`, which needs `pip install "wildlife-datasets[inpainting]"`. Similarly, one CZoo image with its keypoints is exported into `docs/images/CZoo/` and `docs/csv/CZoo.csv` for the keypoints page. Four MacaqueFaces images are copied into the example folder `docs/examples/photos/` for the page on creating datasets. The used datasets (SeaTurtleID2022, NyalaData with its generated masks and CZoo) need to be downloaded.

Run the scripts from the repository root:

```bash
python scripts/release/metadata.py --root-data PATH_TO_DATASETS --dataset NewDataset
python scripts/release/plot_grid.py --root-data PATH_TO_DATASETS --dataset NewDataset
```

See [docs/adding.md](../../docs/adding.md) for how they are used when adding a new dataset.
