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

metadata = pd.read_csv("docs/csv/MacaqueFaces.csv")
metadata = metadata.drop("Unnamed: 0", axis=1)
dataset = datasets.MacaqueFaces(".", metadata, check_files=False)
metadata = dataset.metadata
```


# Splits

The crucial part of machine learning is training a method on a training set and evaluating it on a separate testing set. Some datasets contain predefined splits from their original publications. The package also creates new splits for any dataset. The following splits are implemented:

- **closed-set split**. The default split where the testing set does not contain any new individuals. For each sample from the testing set, the goal is to assign some individual from the training set. The name follows from the fact that the population is closed.
- **open-set split**. The split where the testing set contains new individuals. For each sample from the testing set, the goal is to assign some individual from the training set or predict that the sample contain a new individual. The name follows from the fact that the population is open.
- **disjoint-set split**. The split where there are no individuals in both the training and testing sets. For each sample from the testing set, the goal is to assign some individual from the testing set. The name follows from the fact that the two populations are disjoint.

The splits are usually created randomly but in situations where the dataset contains timestamps, it is also possible to create the split based on timestamps. We recommend these splits whenever possible, because random splits overestimate the accuracy, as shown in [importance of metadata](metadata_importance.md). Due to our own random number generator, the splits are the same on every machine and system for the same `seed`.

```python
from wildlife_datasets import datasets, splits

dataset = datasets.MacaqueFaces("data/MacaqueFaces")
metadata = dataset.metadata
```

## Predefined splits

Splits published with the datasets are stored in the `split` column of the dataframe, and additional ones in columns starting with `split_`. The [metadata table](available_metadata.md) shows which datasets have them. They are used directly:

```python
metadata_train = metadata[metadata["split"] == "train"]
metadata_test = metadata[metadata["split"] == "test"]
```

The values of the column depend on the dataset, typically `train`, `val` and `test`, or `query` and `gallery`.

## Using splitters

All splitters have the method `split`, which returns a list of splits. Most splitters return one split, some return several. Each split is a pair of arrays with the labels of the dataframe index of the training and testing sets:

```python
splitter = splits.ClosedSetSplit(0.8)
idx_train, idx_test = splitter.split(metadata)[0]
metadata_train = metadata.loc[idx_train]
metadata_test = metadata.loc[idx_test]
```

All splitters accept the following arguments:

- `seed` sets the random seed.
- `identity_skip` is the identity which is ignored, by default `unknown`. Images of unknown individuals are therefore in neither set.
- `col_label` is the name of the column with identities.

The function `splits.analyze_split(metadata, idx_train, idx_test)` prints the type of the split and the numbers of images and individuals in both sets. It is used in the examples below.

## Splits based on identities

Splits on identities perform the split for each individual separately.

### Closed-set split

The most common split is the closed-set split, where each individual has samples in both the training and testing sets.

```python exec="true" source="above" result="console" session="run"
_quiet_start()  # markdown-exec: hide
splitter = splits.ClosedSetSplit(0.8)
for idx_train, idx_test in splitter.split(metadata):
    splits.analyze_split(metadata, idx_train, idx_test)
print(_quiet_stop())  # markdown-exec: hide
```

This code generates a split, where the training set contains approximately 80% of all samples. Even though this split contains precisely 80%, since the split is done separately for each individual, the real ratio of the training set may be different. 

### Open-set split

In the open-set split, there are some individuals with all their samples only in the testing set. For the remaining individuals, the closed-set split is performed.

```python exec="true" source="above" result="console" session="run"
_quiet_start()  # markdown-exec: hide
splitter = splits.OpenSetSplit(0.8, 0.1)
for idx_train, idx_test in splitter.split(metadata):
    splits.analyze_split(metadata, idx_train, idx_test)
print(_quiet_stop())  # markdown-exec: hide
```

This code generates a split, where approximately 10% of samples are put directly into the testing set. It also specifies that the training set should contain 80% of all samples. As in the previous (and all following) cases, the numbers are only approximate with the actual ratios being 8.92% and 80%. The other possibility to create this split is to prescribe the number of individuals (instead of ratio of samples) which go directly into the testing set.

```python exec="true" source="above" result="console" session="run"
_quiet_start()  # markdown-exec: hide
splitter = splits.OpenSetSplit(0.8, n_class_test=5)
for idx_train, idx_test in splitter.split(metadata):
    splits.analyze_split(metadata, idx_train, idx_test)
print(_quiet_stop())  # markdown-exec: hide
```

### Disjoint-set split

For the disjoint-set split, each individual has all samples either in the training or testing set but never in both. Similarly as in the open-set split, we can create the split either by

```python exec="true" source="above" result="console" session="run"
_quiet_start()  # markdown-exec: hide
splitter = splits.DisjointSetSplit(0.2)
for idx_train, idx_test in splitter.split(metadata):
    splits.analyze_split(metadata, idx_train, idx_test)
print(_quiet_stop())  # markdown-exec: hide
```

or

```python exec="true" source="above" result="console" session="run"
_quiet_start()  # markdown-exec: hide
splitter = splits.DisjointSetSplit(n_class_test=10)
for idx_train, idx_test in splitter.split(metadata):
    splits.analyze_split(metadata, idx_train, idx_test)
print(_quiet_stop())  # markdown-exec: hide
```

The first method put approximately 20% of the samples to the testing set, while the second method puts 10 classes to the testing set.


## Splits based on time

Splits based on time create some cutoff time and put everything before the cutoff time into the training set and everything after the cutoff time into the testing set. Therefore, these splits are not random but deterministic. They need the `date` column and ignore all samples without a date. The only exception is the [encounter-proportion split](#encounter-proportion-split), which needs the `encounter_id` column instead. Since images taken on the same day are often very similar, these splits are harder and more realistic than random splits.

### Time-proportion split

Time-proportion split counts on how many days was each individual observed. Then it puts all samples corresponding to the first half of the observation days to the training set and all remaining to the testing set. All samples of individuals observed only on one day go to the training set. Since all individuals in the testing set are also in the training set, it leads to the closed-set split.

```python exec="true" source="above" result="console" session="run"
_quiet_start()  # markdown-exec: hide
splitter = splits.TimeProportionSplit()
for idx_train, idx_test in splitter.split(metadata):
    splits.analyze_split(metadata, idx_train, idx_test)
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
for idx_train, idx_test in splitter.split(metadata):
    splits.analyze_split(metadata, idx_train, idx_test)
print(_quiet_stop())  # markdown-exec: hide
```

It is also possible to place all samples taken during or after the cutoff year to the testing set by

```python exec="true" source="above" result="console" session="run"
_quiet_start()  # markdown-exec: hide
splitter = splits.TimeCutoffSplit(2015, test_one_year_only=False)
for idx_train, idx_test in splitter.split(metadata):
    splits.analyze_split(metadata, idx_train, idx_test)
print(_quiet_stop())  # markdown-exec: hide
```

It is also possible to create all possible time-cutoff splits for different years by

```python exec="true" source="above" result="console" session="run"
_quiet_start()  # markdown-exec: hide
splitter = splits.TimeCutoffSplitAll()
for idx_train, idx_test in splitter.split(metadata):
    splits.analyze_split(metadata, idx_train, idx_test)
print(_quiet_stop())  # markdown-exec: hide
```

### Encounter-proportion split

Some datasets contain encounters but no dates, for example when the images were extracted from videos. `EncounterProportionSplit` works in the same way as the time-proportion split, but it uses the column `encounter_id` instead of `date`. All images from one encounter are then in the same set:

```python
splitter = splits.EncounterProportionSplit()
idx_train, idx_test = splitter.split(metadata)[0]
```

All samples of individuals with only one encounter go to the training set. Samples without an encounter are ignored.

For each individual, encounters with lower `encounter_id` go to the training set. For the best results, `encounter_id` should therefore be ordered by time, so that the testing set contains later encounters. It should also be a number, because strings are ordered as `1`, `10`, `2`. If the encounters are not ordered by time, the encounters are still not divided between the sets, but the testing set may contain earlier encounters than the training set. When dates are available, we recommend the time-proportion split.

### Random resplit

Since the splits based on time are not random, it is also possible to create similar random splits by 

```python exec="true" source="above" result="console" session="run"
_quiet_start()  # markdown-exec: hide
idx_train, idx_test = splitter.resplit_random(metadata, idx_train, idx_test)
splits.analyze_split(metadata, idx_train, idx_test)
print(_quiet_stop())  # markdown-exec: hide
```

For each individual the number of samples in the training set will be the same for the original and new splits. Since the new splits are random, they do not utilize the time at all. Comparing the accuracy on both splits shows how much the random split overestimates it, as shown in [importance of metadata](metadata_importance.md).

The splitters also contain `resplit_by_features`, which creates a similarity-aware split from image features. Similar images, for example consecutive frames of a video, are then kept in the same set. This method was used to create the splits of WildlifeReID-10k.

If the original split does not use all samples, pass `idx_test` as well. For example, `TimeCutoffSplit` ignores later years by default. Without `idx_test`, the ignored samples are added to the testing set.

```python
idx_train, idx_test = splitter.resplit_by_features(metadata, features, idx_train, idx_test=idx_test)
```
