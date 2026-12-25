# README banner

`banner.png` is drawn by `make_banner.py` from the thumbnails in `img/`.

## Rebuilding the banner

```bash
pip install git+https://github.com/sadda/visual-abstract
python docs/banner/make_banner.py
```

Run from the repository root. The fonts are bundled with visual-abstract, so the result is the same on every machine.

## Regenerating the thumbnails

`make_thumbs.py` recreates `img/` from the original datasets. It needs `wildlife-datasets`, the datasets downloaded under `/data/wildlife_datasets/data` and the generated masks for `GiraffeZebraID`.

```bash
python docs/banner/make_thumbs.py
```

| Thumbnail | Dataset | Licence |
|---|---|---|
| turtle | [SeaTurtleIDHeads](https://wildlifedatasets.github.io/wildlife-datasets/datasets/#seaturtleidheads) | [Other](https://www.kaggle.com/datasets/wildlifedatasets/seaturtleidheads) |
| tiger | [ATRW](https://wildlifedatasets.github.io/wildlife-datasets/datasets/#atrw) | [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/) |
| giraffe | [GiraffeZebraID](https://wildlifedatasets.github.io/wildlife-datasets/datasets/#giraffezebraid) | [CDLA-Permissive](https://cdla.dev/permissive-1-0/) |
| lynx | [CzechLynx](https://wildlifedatasets.github.io/wildlife-datasets/datasets/#czechlynx) | [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/) |
| shark | [WhaleSharkID](https://wildlifedatasets.github.io/wildlife-datasets/datasets/#whalesharkid) | [CDLA-Permissive](https://cdla.dev/permissive-1-0/) |
| chimp | [CTai](https://wildlifedatasets.github.io/wildlife-datasets/datasets/#ctai) | [Other](https://github.com/cvjena/chimpanzee_faces/blob/master/README.md) |
| zebra_mask | [GiraffeZebraID](https://wildlifedatasets.github.io/wildlife-datasets/datasets/#giraffezebraid) (mask by [Upadhyay et al. 2026](https://arxiv.org/abs/2611.06864)) | [CDLA-Permissive](https://cdla.dev/permissive-1-0/) |
