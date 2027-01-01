# WildlifeReID-10k

Code for creating and analyzing the [WildlifeReID-10k](https://www.kaggle.com/datasets/wildlifedatasets/wildlifereid-10k) dataset. The data are expected in `/data/wildlife_datasets/data`.

| File | Description |
|---|---|
| `prepare_wildlife_reid_10k.ipynb` | Creates the dataset: copies the images of all datasets, applies bounding boxes and masks, combines the metadata and creates the time-aware or similarity-aware splits. |
| `extract_features.py` | Extracts features by DINOv2, MegaDescriptor or MiewID into `features_*/`. The features are needed for the similarity-aware splits. |
| `analyze_wildlife_reid_10k.ipynb` | Statistics of the dataset (species, images, individuals, licenses, sizes). Tables and figures are saved into `results/`. |
| `split_comparison.ipynb` | Compares the proposed splits with random splits by evaluating models on both. |
| `thresholds.py` | Split type and similarity threshold for each dataset. |
| `utils.py` | Helper functions for splitting, clustering, predictions and plotting. |

The preparation needs to be run in two passes: first with `copy_files=True` and `add_split=False`, then `extract_features.py`, and finally with `copy_files=False` and `add_split=True`.
