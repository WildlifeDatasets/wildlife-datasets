# Release

Scripts that create the assets used in the documentation and the README. Run them before a release or after adding a dataset.

- `metadata.py`: creates `docs/csv/metadata.csv`, which lists for each dataset the fraction of images with a non-missing value in each optional column (bounding boxes, segmentation, dates, keypoints, ...). The table is shown on the [metadata page](../../docs/metadata.md). Without `--dataset`, all datasets are loaded and the table is created from scratch. With `--dataset`, only the row of the given dataset is added or replaced.
- `plot_grid.py`: saves a grid of sample images for each dataset into `docs/images/grid_{name}.png`. The grids are shown on the dataset pages of the documentation. Compilations of other datasets (`original_dataset=False` in the summary) are skipped. Without `--dataset`, grids of all datasets are created. With `--dataset`, only the grid of the given dataset is created.
- `analysis.ipynb`: prints the summary tables of the datasets as LaTeX tables. They are rendered into the summary images in the README. All datasets need to be downloaded.

Run the scripts from the repository root:

```bash
python scripts/release/metadata.py --root-data PATH_TO_DATASETS --dataset NewDataset
python scripts/release/plot_grid.py --root-data PATH_TO_DATASETS --dataset NewDataset
```

See [docs/adding.md](../../docs/adding.md) for how they are used when adding a new dataset.
