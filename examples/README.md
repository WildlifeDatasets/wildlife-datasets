# Examples

Notebooks showing how to use the package. Run them from this folder. Most of them download their dataset into `../data` (the `data` folder in the repository root), which is reused when the notebook is run again. If needed, install the local package with `pip install -e ..`.

| Notebook | Description |
|---|---|
| `introduction.ipynb` | Introduction to the package: loading a dataset, inspecting its metadata, computing statistics and creating time-aware splits. Uses SeaTurtleID2022, which must be downloaded first. |
| `datasets_overview.ipynb` | Listing the available datasets, comparing their summaries and selecting datasets for an experiment. No dataset needs to be downloaded. |
| `split_test.ipynb` | Splitting a dataset into training and testing sets: closed-set, open-set, disjoint-set and time-aware splits. Uses MacaqueFaces. |
| `masks.ipynb` | Loading segmentation masks, creating foreground, background and silhouette views and applying the same transformations to an image and its mask. Optionally reconstructs the background with Moebius, which requires `pip install -e "..[inpainting]"`. Uses NyalaData. |
| `keypoints.ipynb` | Loading and plotting keypoints and using them to align faces. Uses CZoo. |
| `cfr.ipynb` | Inference with MegaDescriptor-T-224 and evaluation by Recall@k, random Recall@k, CFR and SSI. Requires `torch`, `torchvision` and `timm`. Uses NyalaData. See also the [CFR guide](https://wildlifedatasets.github.io/wildlife-datasets/cfr/). |
