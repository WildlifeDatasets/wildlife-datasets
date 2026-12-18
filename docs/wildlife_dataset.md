```python exec="true" session="run"
from wildlife_datasets.datasets import MacaqueFaces
import pandas as pd

df = pd.read_csv('docs/csv/MacaqueFaces.csv')
df = df.drop('Unnamed: 0', axis=1)
root0 = 'docs/images'
dataset = MacaqueFaces(root0, df)
```

# WildlifeDataset class

The class `WildlifeDataset` is the core of the WildlifeDatasets package. It implements `__len__` and `__getitem__`, which means that individual images can be accessed by indexing the class. Indexing returns an item containing the image, its identity, bounding box and segmentation mask (if available).

```python
from wildlife_datasets.datasets import MacaqueFaces, SeaTurtleID2022

root = 'data/MacaqueFaces'
dataset = MacaqueFaces(root)
dataset[0].image
```

![](images/MacaqueFaces/Contrast/Dan/Macaque_Face_1.jpg)

This automatically loads the image at the zeroth position.
```python exec="true" source="above" session="run" result="console" 
dataset.df.iloc[0]
print(dataset.df.iloc[0]) # markdown-exec: hide
```


## Loading identities

The identity of each item is stored in `label`.

```python
dataset[0].label
```
```python exec="true" session="run" result="console" 
print(dataset[0].label)
```

The identities of all images are stored in the `identity` column of `dataset.df`. If numerical values are needed, use `pd.factorize(dataset.df["identity"])`.

```python
dataset.df["identity"][0]
```
```python exec="true" session="run" result="console" 
print(dataset.df["identity"][0])
```

## Loading bounding boxes

Multiple datasets, such as [SeaTurtleID2022](https://www.kaggle.com/datasets/wildlifedatasets/seaturtleid2022), contain bounding boxes and segmentation masks. Then it may be advantageous to load the cropped images. This is done by providing a string to the `view` keyword. 

```python
dataset = SeaTurtleID2022('data/SeaTurtleID2022', view='bbox')
dataset[0].image
```

The following grid figure shows the possible outcomes of the keyword.

![](images/loading_methods.png)


## Applying views

The first image has 100x100 pixels.

```python
dataset = MacaqueFaces(root)
dataset[0].image.size
```
```python exec="true" session="run" result="console" 
dataset = MacaqueFaces(root0, df)
print(dataset[0].image.size)
```

When a change of the image, such as resizing or rotating, is needed, pass a function to the `view` keyword. The function receives a PIL image and must return a PIL image. This example resizes the original image from 100x100 to 200x200 pixels.

```python
resize = lambda x: x.resize((200, 200))
dataset = MacaqueFaces(root, view=resize)
dataset[0].image.size
```
```python exec="true" session="run" result="console" 
resize = lambda x: x.resize((200, 200))
dataset = MacaqueFaces(root0, df, view=resize)
print(dataset[0].image.size)
```

Multiple views can be combined in a list, which applies them in order. This example first crops the image to its bounding box and then resizes it.

```python
dataset = SeaTurtleID2022('data/SeaTurtleID2022', view=['bbox', resize])
dataset[0].image.size
```
