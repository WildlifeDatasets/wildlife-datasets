# Using your own images

Choose a loader based on where you keep your animal labels. Each loader creates a [catalogue](./dataframe.md) in `dataset.metadata` with one row per image. The `image_id` identifies the photograph and `identity` identifies the animal. Several photographs can show the same animal.

| How are your images organized? | Loader | Source of animal labels |
| --- | --- | --- |
| Images in a folder or a mix of subfolders | `Dataset_Folder` | All identities start as `unknown` |
| A folder for each individual animal | `Dataset_FolderStructured` | Folder names |
| A CSV with one row per photograph | `Dataset_Metadata` | The `identity` column |

For the folder and CSV examples, put two photographs at `photos/lynx01/a.jpg` and `photos/lynx02/b.jpg`. Run the code from the directory containing `photos`.

## Start with unlabelled images

`Dataset_Folder` searches the folder and its subfolders. Even if a folder name looks like an animal label, the loader assigns `unknown`.

```python
from wildlife_datasets import datasets

dataset = datasets.Dataset_Folder(root="photos")
print(dataset.metadata[["path", "identity", "image_id"]])
```

Leave `remove_unknown` at its default of `False` here. Setting it to `True` would remove every row in this example.

## Read identities from folder names

By default, `Dataset_FolderStructured` expects every image to be exactly one directory below the root. Give each individual its own folder. In this example the identities are `lynx01` and `lynx02`.

```python
from wildlife_datasets import datasets

dataset = datasets.Dataset_FolderStructured(root="photos")
print(dataset.metadata[["path", "identity"]])
```

### Keep database and query images in one catalogue

Suppose you have reference photographs in `database` and want to match new photographs in `query` against them. For this example, arrange four images as follows.

```text
survey/
    database/lynx01/a.jpg
    database/lynx02/b.jpg
    query/lynx01/c.jpg
    query/lynx02/d.jpg
```

Set `levels` to name the columns corresponding to each folder below `survey`, in order. Load all four images together, then select the rows for each split. This keeps the same `image_id` values as the full catalogue.

```python
from wildlife_datasets import datasets

dataset = datasets.Dataset_FolderStructured(
    root="survey", levels=("split", "identity")
)
database = dataset.metadata.loc[dataset.metadata["split"] == "database"].copy()
query = dataset.metadata.loc[dataset.metadata["split"] == "query"].copy()
```

Each image must be exactly as many folders deep as there are entries in `levels`. Use `None` to ignore a level. If you omit `"identity"`, identities default to `unknown`.

## Load a CSV and keep your own image IDs

Use `Dataset_Metadata` when you already maintain a catalogue or need the same image IDs across separate imports. Save the following as `photos/metadata.csv`. Each path is relative to `photos`.

```csv
image_id,identity,path
photo-001,lynx01,lynx01/a.jpg
photo-002,lynx02,lynx02/b.jpg
```

```python
from wildlife_datasets import datasets

dataset = datasets.Dataset_Metadata(root="photos")
print(dataset.metadata[["image_id", "identity", "path"]])
```

Supply a unique `image_id` for every image. Keep the same ID when exporting a subset. If the CSV has another name, pass it with `file_name`, for example `file_name="catalogue.csv"`.

## Why can an image ID change between imports?

Both folder loaders pass relative paths to `get_persistent_id`. For paths of the same depth, it skips the leading folders shared by all paths and joins the remaining components with `/`. For a single path, it keeps the whole path. It then calls `create_id`, which takes the first 16 hexadecimal characters of the MD5 hash of each resulting string.

Consider `database/lynx01/a.jpg` in the survey above. If you pass only the database paths, they all begin with `database/`, so that prefix drops out. When you include the query paths, the first folder varies and the prefix stays.

| Paths passed together | Input used to generate the ID for the first photograph |
| --- | --- |
| Database only | `lynx01/a.jpg` |
| Database and query | `database/lynx01/a.jpg` |

You can reproduce the difference without downloading any images.

```python exec="true" source="above" result="console"
from pathlib import Path

import pandas as pd
from wildlife_datasets.datasets import utils

db = ["database/lynx01/a.jpg", "database/lynx02/b.jpg"]
queries = ["query/lynx01/c.jpg", "query/lynx02/d.jpg"]

def ids(paths):
    return utils.get_persistent_id(pd.Series([str(Path(p)) for p in paths]))

alone = ids(db)
together = ids(db + queries)
assert alone.iloc[0] != together.iloc[0]
print(alone.iloc[0], together.iloc[0])
```

If you import photographs in batches, keep a master CSV with permanent image IDs and use `Dataset_Metadata`. This lets you match annotations to the right image even when the set of folders changes.
