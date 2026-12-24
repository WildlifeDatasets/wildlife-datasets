```python exec="true" session="run"
import io
import sys

_stdout_stack = []


def _quiet_start():
    _stdout_stack.append(sys.stdout)
    sys.stdout = io.StringIO()


def _quiet_stop():
    buf = sys.stdout
    sys.stdout = _stdout_stack.pop()
    return buf.getvalue()
```

```python exec="true" session="run"
import pandas as pd

from wildlife_datasets import datasets, splits

df = pd.read_csv("docs/csv/MacaqueFaces.csv")
df = df.drop("Unnamed: 0", axis=1)
dataset = datasets.MacaqueFaces(".", df)
df = dataset.metadata
```


# Splits

The crucial part of machine learning is training a method on a training set and evaluating it on a separate testing set. Some datasets contain predefined splits from their original publications. The package also creates new splits for any dataset. The following splits are implemented:

- **closed-set split**. The default split where the testing set does not contain any new individuals. For each sample from the testing set, the goal is to assign some individual from the training set. The name follows from the fact that the population is closed.
- **open-set split**. The split where the testing set contains new individuals. For each sample from the testing set, the goal is to assign some individual from the training set or predict that the sample contain a new individual. The name follows from the fact that the population is open.
- **disjoint-set split**. The split where there are no individuals in both the training and testing sets. For each sample from the testing set, the goal is to assign some individual from the testing set. The name follows from the fact that the two populations are disjoint.

The splits are usually created randomly but in situations where the dataset contains timestamps, it is also possible to create the split based on timestamps. Due to our own random number generator, the splits are the same on every machine and system for the same `seed`. We followed the presentation from [this paper](https://arxiv.org/abs/2211.10307). The recommended settings for comparable results are listed in [default splits](default_splits.md).

We assume that we have already [downloaded](./tutorial_datasets.md#downloading-a-dataset) the MacaqueFaces dataset. Then we load the dataset and the dataframe.

```python
from wildlife_datasets import datasets, splits

dataset = datasets.MacaqueFaces("data/MacaqueFaces")
df = dataset.metadata
```

## Predefined splits

Splits published with the datasets are stored in the `split` column of the dataframe, and additional ones in columns starting with `split_`. The [metadata table](metadata.md) shows which datasets have them. They are used directly:

```python
df_train = df[df["split"] == "train"]
df_test = df[df["split"] == "test"]
```

The values of the column depend on the dataset, typically `train`, `val` and `test`, or `query` and `gallery`.

## Using splitters

All splitters have the method `split`, which returns a list of splits. Most splitters return one split, some return several. Each split is a pair of arrays with the labels of the dataframe index of the training and testing sets:

```python
splitter = splits.ClosedSetSplit(0.8)
idx_train, idx_test = splitter.split(df)[0]
df_train, df_test = df.loc[idx_train], df.loc[idx_test]
```

All splitters accept the following arguments:

- `seed` sets the random seed (default 666). Different seeds create different splits.
- `identity_skip` is the identity which is ignored, by default `unknown`. Images of unknown individuals are therefore in neither set.
- `col_label` is the name of the column with identities.

The function `splits.analyze_split(df, idx_train, idx_test)` prints the type of the split and the numbers of images and individuals in both sets. It is used in the examples below.

## Splits based on identities

Splits on identities perform the split for each individual separately. All these splits are random.

### Closed-set split

The most common split is the closed-set split, where each individual has samples in both the training and testing sets.

```python exec="true" source="above" result="console" session="run"
_quiet_start()  # markdown-exec: hide
splitter = splits.ClosedSetSplit(0.8)
for idx_train, idx_test in splitter.split(df):
    splits.analyze_split(df, idx_train, idx_test)
print(_quiet_stop())  # markdown-exec: hide
```

This code generates a split, where the training set contains approximately 80% of all samples. Even though this split contains precisely 80%, since the split is done separately for each individual, the real ratio of the training set may be different. The outputs of the splitter are labels of the dataframe index, not positions, and, therefore, we access the training and testing sets by

```python
df_train, df_test = df.loc[idx_train], df.loc[idx_test]
```

### Open-set split

In the open-set split, there are some individuals with all their samples only in the testing set. For the remaining individuals, the closed-set split is performed.

```python exec="true" source="above" result="console" session="run"
_quiet_start()  # markdown-exec: hide
splitter = splits.OpenSetSplit(0.8, 0.1)
for idx_train, idx_test in splitter.split(df):
    splits.analyze_split(df, idx_train, idx_test)
print(_quiet_stop())  # markdown-exec: hide
```

This code generates a split, where approximately 10% of samples are put directly into the testing set. It also specifies that the training set should contain 80% of all samples. As in the previous (and all following) cases, the numbers are only approximate with the actual ratios being 8.92% and 80%. The other possibility to create this split is to prescribe the number of individuals (instead of ratio of samples) which go directly into the testing set.

```python exec="true" source="above" result="console" session="run"
_quiet_start()  # markdown-exec: hide
splitter = splits.OpenSetSplit(0.8, n_class_test=5)
for idx_train, idx_test in splitter.split(df):
    splits.analyze_split(df, idx_train, idx_test)
print(_quiet_stop())  # markdown-exec: hide
```

### Disjoint-set split

For the disjoint-set split, each individual has all samples either in the training or testing set but never in both. Similarly as in the open-set split, we can create the split either by

```python exec="true" source="above" result="console" session="run"
_quiet_start()  # markdown-exec: hide
splitter = splits.DisjointSetSplit(0.2)
for idx_train, idx_test in splitter.split(df):
    splits.analyze_split(df, idx_train, idx_test)
print(_quiet_stop())  # markdown-exec: hide
```

or

```python exec="true" source="above" result="console" session="run"
_quiet_start()  # markdown-exec: hide
splitter = splits.DisjointSetSplit(n_class_test=10)
for idx_train, idx_test in splitter.split(df):
    splits.analyze_split(df, idx_train, idx_test)
print(_quiet_stop())  # markdown-exec: hide
```

The first method put approximately 20% of the samples to the testing set, while the second method puts 10 classes to the testing set.


## Splits based on time

Splits based on time create some cutoff time and put everything before the cutoff time into the training set and everything after the cutoff time into the testing set. Therefore, these splits are not random but deterministic. They need the `date` column and ignore all samples without a date. Since images taken on the same day are often very similar, these splits are harder and more realistic than random splits.

### Time-proportion split

Time-proportion split counts on how many days was each individual observed. Then it puts all samples corresponding to the first half of the observation days to the training set and all remaining to the testing set. It ignores all individuals observed only on one day. Since all individuals are both in the training and testing set, it leads to the closed-set split.

```python exec="true" source="above" result="console" session="run"
_quiet_start()  # markdown-exec: hide
splitter = splits.TimeProportionSplit()
for idx_train, idx_test in splitter.split(df):
    splits.analyze_split(df, idx_train, idx_test)
print(_quiet_stop())  # markdown-exec: hide
```

Even though the split is non-random, it still requires the seed because of the [random resplit](#random-resplit).

`TimeProportionOpenSetSplit` first puts some individuals only into the testing set, in the same way as the open-set split, and then performs the time-proportion split on the remaining individuals:

```python
splitter = splits.TimeProportionOpenSetSplit(0.5, n_class_test=5)
```

### Time-cutoff split

While the time-proportion split selects a different cutoff day for each individual, the time-cutoff split creates one cutoff year for the whole dataset. All samples taken before the cutoff year go the training set, while all samples taken during the cutoff year go to the testing set. Since some individuals may be present only in the testing set, this split is usually an open-set split.

```python exec="true" source="above" result="console" session="run"
_quiet_start()  # markdown-exec: hide
splitter = splits.TimeCutoffSplit(2015)
for idx_train, idx_test in splitter.split(df):
    splits.analyze_split(df, idx_train, idx_test)
print(_quiet_stop())  # markdown-exec: hide
```

It is also possible to place all samples taken during or after the cutoff year to the testing set by

```python exec="true" source="above" result="console" session="run"
_quiet_start()  # markdown-exec: hide
splitter = splits.TimeCutoffSplit(2015, test_one_year_only=False)
for idx_train, idx_test in splitter.split(df):
    splits.analyze_split(df, idx_train, idx_test)
print(_quiet_stop())  # markdown-exec: hide
```

It is also possible to create all possible time-cutoff splits for different years by

```python exec="true" source="above" result="console" session="run"
_quiet_start()  # markdown-exec: hide
splitter = splits.TimeCutoffSplitAll()
for idx_train, idx_test in splitter.split(df):
    splits.analyze_split(df, idx_train, idx_test)
print(_quiet_stop())  # markdown-exec: hide
```

### Random resplit

Since the splits based on time are not random, it is also possible to create similar random splits by 

```python exec="true" source="above" result="console" session="run"
_quiet_start()  # markdown-exec: hide
idx_train, idx_test = splitter.resplit_random(df, idx_train, idx_test)
splits.analyze_split(df, idx_train, idx_test)
print(_quiet_stop())  # markdown-exec: hide
```

For each individual the number of samples in the training set will be the same for the original and new splits. Since the new splits are random, they do not utilize the time at all.

The splitters also contain `resplit_by_features`, which creates a similarity-aware split from image features. Similar images, for example consecutive frames of a video, are then kept in the same set. This method was used to create the splits of WildlifeReID-10k.

## Visualizing time-aware splits

For datasets with dates, `splits.visualize_split(df_train, df_test)` plots the dates of the training and testing images of each individual. The argument `selection` limits the plot to some individuals, for example `selection=10` plots the first ten. The following figure shows a time-proportion split of SeaTurtleID2022:

```python
df = dataset.metadata.copy()
df["date"] = pd.to_datetime(df["date"])
idx_train, idx_test = splits.TimeProportionSplit().split(df)[0]
splits.visualize_split(df.loc[idx_train], df.loc[idx_test], selection=10)
```

![](images/split_time.png)

Each row is one individual. For each individual, its older images are in the training set and its newer images in the testing set.
