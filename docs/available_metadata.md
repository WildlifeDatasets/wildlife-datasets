# Available metadata

The original datasets store dates, viewpoints or encounters in file names, folders, image EXIF data or separate tables, if at all. WildlifeDatasets extracts them into columns with the same name and meaning in all datasets. The same code therefore works for every dataset with the given column, for example to create [realistic splits](metadata_importance.md) based on `date` or `encounter_id`.

The table below shows the share of images with each [optional metadata field](dataset_format.md#optional-columns). A checkmark ✓ means every image has a value, a percentage means some images have a value, and a blank means there are no values. An image counts toward `split` if it has a value in `split` or any `split_*` column. It counts toward `latitude/longitude` if both coordinates are present on the same row. The column `segmentation` counts images with a mask, either provided with the dataset or [generated](masks.md). The table excludes MetaDatasets, segmented variants, and dataset-specific columns.

<div class="metadata-table" markdown>

```python exec="true"
import pandas as pd

df = pd.read_csv("docs/csv/metadata.csv", index_col="dataset")
footnotes = {
    ("BrownBearHeads", "keypoints"): 1,
    ("CHIRP", "keypoints"): 1,
    ("Melops", "keypoints"): 1,
    ("Melops", "bbox"): 2,
}


def format_cell(dataset, column, value):
    if pd.isna(value):
        return ""
    text = "✓" if value == 1 else (f"{int(100 * value)}%" if value >= 0.01 else "<1%")
    if (dataset, column) in footnotes:
        text += f"<sup>{footnotes[dataset, column]}</sup>"
    return text


print("| Dataset | " + " | ".join(df.columns) + " |")
print("|:--|" + "|".join(":-:" for _ in df.columns) + "|")
for dataset, row in df.iterrows():
    cells = [format_cell(dataset, column, value) for column, value in row.items()]
    print(f"| {dataset} | " + " | ".join(cells) + " |")
print("| **Total** | " + " | ".join(f"**{n}**" for n in df.notna().sum()) + " |")
```

</div>

<sup>1</sup> Requires `load_keypoints=True` when creating the dataset, for example `datasets.CHIRP(root, load_keypoints=True)`.<br>
<sup>2</sup> Requires the `bbox` argument when creating the dataset, for example `datasets.Melops(root, bbox="head")`.
