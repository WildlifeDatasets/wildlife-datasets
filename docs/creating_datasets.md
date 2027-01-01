```python exec="true" session="creating"
import os

import pandas as pd

cwd = os.getcwd()
os.chdir("docs/examples")
```

# Creating a dataset

A dataset is a subclass of `WildlifeDataset` whose method `create_catalogue` returns the [metadata](dataset_format.md) of the images. This page first shows how to write such a class and then the ready-made subclasses, which cover the most common ways of organizing images without writing any code. To add a dataset to the package, continue with [adding datasets to the package](adding.md).

All examples on this page use a folder `photos` with four images of two macaques:

```text
photos/
    Dan/2014-03-19.jpg
    Dan/2015-07-23.jpg
    Judd/2014-06-30.jpg
    Judd/2015-07-21.jpg
```

## Writing a dataset class

The method `create_catalogue` creates a dataframe with at least the columns `image_id`, `identity` and `path`, where `path` is relative to the root folder `self.root`. The following class finds all images and takes the identity from the folder name:

```python exec="true" source="above" result="console" session="creating"
from wildlife_datasets.datasets import WildlifeDataset, utils


class Macaques(WildlifeDataset):
    def create_catalogue(self) -> pd.DataFrame:
        images = utils.find_images(self.root)
        df = pd.DataFrame(
            {
                "identity": images["path"],
                "path": images["path"] + "/" + images["file"],
            }
        )
        df["image_id"] = utils.create_id(df["path"])
        return self.finalize_catalogue(df)


dataset = Macaques("photos")
dataset.metadata
print(dataset.metadata)  # markdown-exec: hide
```

The helper `find_images` lists all images in a folder and its subfolders, and `create_id` creates unique ids from strings such as paths. The method `finalize_catalogue` should be called at the end. It corrects labels, checks that the required columns exist and reorders the columns. After the dataframe is created, the constructor checks that the required columns have the right types, that `image_id` is unique and that all files exist.

Arguments of `create_catalogue` become arguments of the dataset. For example, with `def create_catalogue(self, load_keypoints: bool = False)` the dataset is created by `Macaques("photos", load_keypoints=True)`.

## Ready-made datasets

For the most common layouts of images, there are subclasses of `WildlifeDataset` which already implement `create_catalogue`:

| How are your images organized? | Class | Identities |
| --- | --- | --- |
| A folder for each individual | `Dataset_FolderStructured` | Folder names |
| Any folders | `Dataset_Folder` | All `unknown` |
| A CSV with one row per image | `Dataset_Metadata` | The `identity` column |

### Fixed folder structure

When all images are at the same depth and each folder level has a fixed meaning, such as the identity, use `Dataset_FolderStructured`. With `levels=("identity",)`, which is the default, it does the same as the class above:

```python exec="true" source="above" result="console" session="creating"
from wildlife_datasets.datasets import Dataset_FolderStructured

levels = ("identity",)
dataset = Dataset_FolderStructured("photos", levels=levels)
dataset.metadata
print(dataset.metadata)  # markdown-exec: hide
```

The keyword `levels` specifies the meaning of the folder levels below the root. All images must be exactly as many folders deep as there are entries in `levels`, otherwise an error is raised. Deeper structures add more entries, for example `levels=("location", "identity")` creates the columns `location` and `identity`. Use `None` to ignore a level. 

### Variable folder structure

`Dataset_Folder` finds all images in the folder and its subfolders and sets their identity to `unknown`, even when the folder names look like identities:

```python exec="true" source="above" result="console" session="creating"
from wildlife_datasets.datasets import Dataset_Folder

dataset = Dataset_Folder("photos")
dataset.metadata
print(dataset.metadata)  # markdown-exec: hide
```

This class is often used with `modify_metadata`. All ready-made datasets call this method after creating the dataframe and before `finalize_catalogue`. By default, it does nothing. Override it in a subclass to add, change or remove rows and columns. The following example extracts the identities from the folder names and the dates from the file names:

```python exec="true" source="above" result="console" session="creating"
from pathlib import Path


class MacaquesWithDates(Dataset_Folder):
    def modify_metadata(self, df: pd.DataFrame) -> pd.DataFrame:
        df["identity"] = df["path"].map(lambda path: Path(path).parent.name)
        df["date"] = df["path"].map(lambda path: Path(path).stem)
        return df


dataset = MacaquesWithDates("photos")
dataset.metadata
print(dataset.metadata)  # markdown-exec: hide
```


### Metadata in a CSV file

`Dataset_Metadata` reads the file `metadata.csv` from the root folder. It must contain the columns `image_id`, `identity` and `path`, where `path` is relative to the root folder:

```python exec="true" result="console" session="creating"
print(open("photos/metadata.csv").read())
```

```python exec="true" source="above" result="console" session="creating"
from wildlife_datasets.datasets import Dataset_Metadata

dataset = Dataset_Metadata("photos")
dataset.metadata
print(dataset.metadata)  # markdown-exec: hide
```

A file with a different name is loaded by `file_name`, for example `Dataset_Metadata("photos", file_name="catalogue.csv")`. As with the other ready-made datasets, `modify_metadata` can be overridden, for example to add columns computed from the CSV.

## Image IDs

`Dataset_Folder` and `Dataset_FolderStructured` create `image_id` from the paths of the images. The ids therefore depend on which folders are loaded. The image `Dan/2014-03-19.jpg` gets a different id when the folder `Dan` is loaded alone than when the whole `photos` is loaded:

```python exec="true" source="above" result="console" session="creating"
alone = Dataset_Folder("photos/Dan").metadata
together = Dataset_Folder("photos").metadata

print(alone.loc[alone["path"] == "./2014-03-19.jpg", "image_id"].iloc[0])
print(together.loc[together["path"] == "Dan/2014-03-19.jpg", "image_id"].iloc[0])
```

Despite this, ids derived from paths are useful. Unlike a running number, the id of an image does not depend on the other images, so it stays the same when new images are added or old ones removed, as long as the image keeps its path and the root folder stays the same. This allows [WildlifeTools](https://github.com/WildlifeDatasets/wildlife-tools) to cache computed results, such as extracted features, by `image_id` and to compute them only for the new images.

If the folders change, keep a CSV with permanent ids and use `Dataset_Metadata`.

??? note "How are the ids created?"

    Both folder datasets pass the paths relative to the root folder to `utils.get_persistent_id`. It skips the leading folders shared by all paths and joins the remaining folders with `/`. For example, if the root is `photos` but it contains only the folder `Dan`, then `Dan` is skipped. For a single path, it keeps the whole path. It then calls `create_id`, which takes the first 16 hexadecimal characters of the MD5 hash of each string. In the example above, the id is computed from `2014-03-19.jpg` and from `Dan/2014-03-19.jpg`.

```python exec="true" session="creating"
os.chdir(cwd)
```
