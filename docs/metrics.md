# Evaluation metrics

The module `wildlife_datasets.metrics` contains metrics for evaluating re-identification methods. They follow the interface of [scikit-learn](https://scikit-learn.org/stable/modules/model_evaluation.html): they take the true labels and the predictions and return a number.

```python
from wildlife_datasets import metrics
```

## Closed-set metrics

In the closed-set setting, every testing image shows an individual from the training set. The prediction is the identity of one of these individuals.

```python exec="true" source="above" result="console" session="metrics"
from wildlife_datasets import metrics

y_true = ["A", "A", "A", "A", "B", "C"]
y_pred = ["A", "A", "A", "A", "A", "A"]

print(metrics.accuracy(y_true, y_pred))
print(metrics.balanced_accuracy(y_true, y_pred))
```

| Function | Description |
|---|---|
| `accuracy` | Fraction of correct predictions. |
| `balanced_accuracy` | Accuracy computed for each individual and then averaged, so that each individual has the same weight. |
| `precision` | Macro-averaged precision. |
| `recall` | Macro-averaged recall. |
| `f1` | Macro-averaged F1 score. |
| `class_average_accuracy` | Average of one-vs-rest accuracies of all individuals. |

Re-identification datasets are usually highly imbalanced: some individuals have hundreds of images, others only a few. Accuracy is then dominated by the most frequent individuals. In the example above, predicting always the most frequent individual gives accuracy 0.67 but balanced accuracy only 0.33. We therefore recommend reporting balanced accuracy together with accuracy.

## Open-set metrics

In the open-set setting, the testing set contains individuals which are not in the training set. The method should recognize the known individuals and predict a special label, such as `"new"`, for the new ones. The metrics need this label as the `new_class` argument.

```python exec="true" source="above" result="console" session="metrics"
y_true = ["A", "A", "B", "new", "new"]
y_pred = ["A", "B", "B", "new", "A"]

print(metrics.accuracy_known_samples(y_true, y_pred, new_class="new"))
print(metrics.accuracy_unknown_samples(y_true, y_pred, new_class="new"))
print(metrics.normalized_accuracy(y_true, y_pred, new_class="new", mu=0.5))
```

| Function | Description |
|---|---|
| `accuracy_known_samples` | Accuracy on images of known individuals. |
| `accuracy_unknown_samples` | Accuracy on images of new individuals, i.e. how often they are predicted as new. |
| `normalized_accuracy` | `mu * known + (1 - mu) * unknown` combination of the two previous metrics. |
| `auc_roc_new_class` | Area under the ROC curve for detecting new individuals from a score, where a high score means a known individual. |

The closed-set metrics also accept `new_class`, which is then handled as an additional class.

### BAKS and BAUS

BAKS (balanced accuracy on known samples) and BAUS (balanced accuracy on unknown samples) are balanced versions of the two accuracies above. Instead of a label for new individuals in `y_true`, they take the list of individuals which appear only in the testing set. These individuals keep their original identities in `y_true`, so that the accuracy can be balanced over them.

```python exec="true" source="above" result="console" session="metrics"
y_true = ["A", "A", "B", "C", "C", "D"]
y_pred = ["A", "B", "B", "new", "new", "A"]
identity_test_only = ["C", "D"]

print(metrics.BAKS(y_true, y_pred, identity_test_only))
print(metrics.BAUS(y_true, y_pred, identity_test_only, new_class="new"))
```

BAKS is the balanced accuracy on individuals A and B. BAUS is the fraction of images of C and D predicted as new, averaged over the two individuals. These metrics were used to evaluate the AnimalCLEF2025 competition. For splits created by the package, the individuals only in the testing set are

```python
identity_test_only = list(set(df_test["identity"]) - set(df_train["identity"]))
```

## Ranking metrics

Some methods return a ranked list of candidate identities instead of a single prediction, for example the identities of the most similar images in the database. Mean average precision evaluates these rankings:

```python exec="true" source="above" result="console" session="metrics"
y_true = ["A", "B"]
y_pred = [["A", "C", "B"], ["C", "B", "B"]]

print(metrics.mean_average_precision(y_true, y_pred))
```

`average_precision` computes the same metric for one image.

## Shortcut metrics

The metrics `cfr` and `ssi` measure whether a model identifies the animal itself or relies on its background. They are described in [CFR and SSI](cfr.md).

## Full reference

The arguments of all metrics are described in the [API reference](api.md#metrics).
