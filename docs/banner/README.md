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
| turtle | SeaTurtleIDHeads | Other |
| tiger | ATRW | CC BY-NC-SA 4.0 |
| giraffe | GiraffeZebraID | CDLA-Permissive |
| lynx | CzechLynx | CC BY-NC-SA 4.0 |
| shark | WhaleSharkID | CDLA-Permissive |
| chimp | CTai | Other |
| zebra_mask | GiraffeZebraID (mask by Upadhyay et al. 2026) | CDLA-Permissive |
