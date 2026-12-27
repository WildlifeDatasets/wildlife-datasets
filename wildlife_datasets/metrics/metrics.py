import numpy as np
import pandas as pd
import sklearn.metrics as skm


def unify_types(
    y_true: list,
    y_pred: list,
    new_class: int | str | None = None,
) -> tuple[list, list, int | str]:
    """Unifies label types.

    If `new_class` is string and labels integers (or the other way round),
    it converts them to integers to allow to us numpy arrays.
    If it is `None`, it only checks for compatibility of `y_true` and `y_pred`.

    Args:
        y_true (List): List of true labels.
        y_pred (List): List of predictions.
        new_class (Optional[Union[int, str]], optional): Name of the new class.

    Returns:
        Unified label types.
    """

    if new_class is not None:
        y_all = list(set(y_true).union(set(y_pred)) - set([new_class]))
    else:
        y_all = list(set(y_true).union(set(y_pred)))
    is_integer = pd.api.types.is_integer_dtype(pd.Series(y_all))
    is_string = pd.api.types.is_string_dtype(pd.Series(y_all))
    if not is_integer and not is_string:
        raise ValueError("Labels have mixed types. Convert all to int or str.")
    if is_string and isinstance(new_class, (int, np.integer)):
        encoder = {new_class: new_class}
        for i, y in enumerate(y_all):
            encoder[y] = new_class + 1 + i
        y_true = [encoder[y] for y in y_true]
        y_pred = [encoder[y] for y in y_pred]
    if is_integer and isinstance(new_class, str):
        encoder = {new_class: int(np.min(y_all)) - 1}
        for i, y in enumerate(y_all):
            encoder[y] = y
        y_true = [encoder[y] for y in y_true]
        y_pred = [encoder[y] for y in y_pred]
        new_class = encoder[new_class]
    return y_true, y_pred, new_class


def check_lengths(y_true: list, y_pred: list) -> None:
    """Checks that there is one prediction for each true label.

    Args:
        y_true (List): List of true labels.
        y_pred (List): List of predictions.
    """

    if len(y_true) != len(y_pred):
        raise ValueError("y_true and y_pred must have the same length.")


def accuracy(
    y_true: list,
    y_pred: list,
    new_class: int | str | None = None,
) -> float:
    """Computes the accuracy.

    If `new_class` is specified, it handles it as a additional class.

    Args:
        y_true (List): List of true labels.
        y_pred (List): List of predictions.
        new_class (Optional[Union[int, str]], optional): Name of the new class.

    Returns:
        Computed accuracy.
    """

    check_lengths(y_true, y_pred)
    y_true, y_pred, new_class = unify_types(y_true, y_pred, new_class)
    return np.mean(np.array(y_pred) == np.array(y_true))


def balanced_accuracy(
    y_true: list,
    y_pred: list,
    new_class: int | str | None = None,
) -> float:
    """Computes the balanced accuracy.

    If `new_class` is specified, it handles it as a additional class.
    Each class has the same weight irregardless of the number of samples.
    If equals to macro recall unless there are predictions
    contain classes not in the true labels.

    Args:
        y_true (List): List of true labels.
        y_pred (List): List of predictions.
        new_class (Optional[Union[int, str]], optional): Name of the new class.

    Returns:
        Computed balanced accuracy.
    """

    y_true, y_pred, new_class = unify_types(y_true, y_pred, new_class)
    C = skm.confusion_matrix(y_true, y_pred)
    with np.errstate(divide="ignore", invalid="ignore"):
        per_class = np.diag(C) / C.sum(axis=1)
    return np.mean(per_class[~np.isnan(per_class)])


def class_average_accuracy(
    y_true: list,
    y_pred: list,
    new_class: int | str | None = None,
) -> float:
    """Computes the class average accuracy.

    If `new_class` is specified, it handles it as a additional class.

    Args:
        y_true (List): List of true labels.
        y_pred (List): List of predictions.
        new_class (Optional[Union[int, str]], optional): Name of the new class.

    Returns:
        Computed class average accuracy.
    """

    y_true, y_pred, new_class = unify_types(y_true, y_pred, new_class)
    C = skm.multilabel_confusion_matrix(y_true, y_pred)
    return np.mean([C_i[0, 0] + C_i[1, 1] for C_i in C]) / np.sum(C[0])


def precision(
    y_true: list,
    y_pred: list,
    new_class: int | str | None = None,
) -> float:
    """Computes the (macro-averaged) precision.

    If `new_class` is specified, it handles it as a additional class.

    Args:
        y_true (List): List of true labels.
        y_pred (List): List of predictions.
        new_class (Optional[Union[int, str]], optional): Name of the new class.

    Returns:
        Computed precision.
    """

    y_true, y_pred, new_class = unify_types(y_true, y_pred, new_class)
    return skm.precision_score(y_true, y_pred, average="macro", zero_division=0)


def recall(y_true: list, y_pred: list, new_class: int | str | None = None, ignore_empty: bool = False) -> float:
    """Computes the (macro-averaged) recall.

    If `new_class` is specified, it handles it as a additional class.

    Args:
        y_true (List): List of true labels.
        y_pred (List): List of predictions.
        new_class (Optional[Union[int, str]], optional): Name of the new class.
        ignore_empty (bool, optional): Whether classes not in true labels should be ignored for averaging.

    Returns:
        Computed recall.
    """

    y_true, y_pred, new_class = unify_types(y_true, y_pred, new_class)
    if ignore_empty:
        C = skm.multilabel_confusion_matrix(y_true, y_pred)
        return np.mean([C_i[1, 1] / (C_i[1, 0] + C_i[1, 1]) for C_i in C if C_i[1, 0] + C_i[1, 1] > 0])
    else:
        return skm.recall_score(y_true, y_pred, average="macro", zero_division=0)


def f1(
    y_true: list,
    y_pred: list,
    new_class: int | str | None = None,
) -> float:
    """Computes the (macro-averaged) F1 score.

    If `new_class` is specified, it handles it as a additional class.

    Args:
        y_true (List): List of true labels.
        y_pred (List): List of predictions.
        new_class (Optional[Union[int, str]], optional): Name of the new class.

    Returns:
        Computed F1 score.
    """

    y_true, y_pred, new_class = unify_types(y_true, y_pred, new_class)
    return skm.f1_score(y_true, y_pred, average="macro", zero_division=0)


def accuracy_known_samples(
    y_true: list,
    y_pred: list,
    new_class: int | str,
) -> float:
    """Computes the accuracy on known samples.

    Samples of new (unknown) class are ignored.
    Returns `np.nan` if there are no known samples.

    Args:
        y_true (List): List of true labels.
        y_pred (List): List of predictions.
        new_class (Union[int, str]): Name of the new class.

    Returns:
        Computed accuracy on known samples.
    """

    check_lengths(y_true, y_pred)
    y_true, y_pred, new_class = unify_types(y_true, y_pred, new_class)
    y_true = np.array(y_true)
    y_pred = np.array(y_pred)
    known = y_true != new_class
    if sum(known) > 0:
        return np.mean(y_true[known] == y_pred[known])
    else:
        return np.nan


def accuracy_unknown_samples(
    y_true: list,
    y_pred: list,
    new_class: int | str,
) -> float:
    """Computes the accuracy on new (unknown) samples.

    Samples of known classes are ignored.
    Returns `np.nan` if there are no unknown samples.

    Args:
        y_true (List): List of true labels.
        y_pred (List): List of predictions.
        new_class (Union[int, str]): Name of the new class.

    Returns:
        Computed accuracy on unknown samples.
    """

    check_lengths(y_true, y_pred)
    y_true, y_pred, new_class = unify_types(y_true, y_pred, new_class)
    y_true = np.array(y_true)
    y_pred = np.array(y_pred)
    unknown = y_true == new_class
    if sum(unknown) > 0:
        return np.mean(y_true[unknown] == y_pred[unknown])
    else:
        return np.nan


def normalized_accuracy(y_true: list, y_pred: list, new_class: int | str, mu: float) -> float:
    """Computes the normalized accuracy.

    It is mu*accuracy on known samples + (1-mu)*accuracy on unknown samples.
    Returns `np.nan` if there are no known samples or no unknown samples.

    Args:
        y_true (List): List of true labels.
        y_pred (List): List of predictions.
        new_class (Union[int, str]): Name of the new class.
        mu (float): Coefficient of the convex combination.

    Returns:
        Computed normalized accuracy.
    """

    aks = accuracy_known_samples(y_true, y_pred, new_class)
    aus = accuracy_unknown_samples(y_true, y_pred, new_class)
    return mu * aks + (1 - mu) * aus


def average_precision(y_true: int | str, y_pred: list) -> float:
    """Computes the average precision (for one sample).

    It computes AP@K, where K is the length of `y_pred`.

    Args:
        y_true (Union[int, str]): The true label.
        y_pred (List): Ranked predictions. First elements have a better rank.

    Returns:
        Computed average precision.
    """

    unify_types([y_true], y_pred)
    a = np.array(y_pred) == y_true
    b = np.linspace(1, 0, len(y_pred))
    if sum(a) == 0:
        return 0
    else:
        return skm.average_precision_score(a, b)


def mean_average_precision(y_true: list, y_pred: list[list]) -> float:
    """Computes the mean average precision (for multiple samples).

    It computes MAP@K, where K is the length of `y_pred[0]`.

    Args:
        y_true (List): List of true labels.
        y_pred (List[List]): List of ranked predictions. First elements have a better rank.

    Returns:
        Computed mean average precision.
    """

    check_lengths(y_true, y_pred)
    y_true = np.array(y_true)
    y_pred = np.array(y_pred)
    return np.mean([average_precision(y_t, y_p) for y_t, y_p in zip(y_true, y_pred)])


def auc_roc_new_class(
    y_true: list,
    y_score: list,
    new_class: int | str,
) -> float:
    """Computes the area under ROC curve for detecting new individuals.

    High score suggests known individual.
    Low score suggests new (unknown) individual.
    It converts the problem to binary (is it new individual or not)
    and computes AUC for it.

    Args:
        y_true (List): List of true labels.
        y_score (List): List of scores.
        new_class (Union[int, str]): Name of the new class.

    Returns:
        Computed area under ROC curve.
    """

    y_true, _, new_class = unify_types(y_true, [], new_class)
    # Higher scores indicate known individuals. Negating integer scores can overflow.
    known = np.array(y_true) != new_class
    return skm.roc_auc_score(known, y_score)


def BAKS(
    y_true: list,
    y_pred: list,
    identity_test_only: list,
    new_class: int | str | None = None,
) -> float:
    """Computes BAKS (balanced accuracy on known samples).

    It ignores `identity_test_only` because they are unknown identities.

    Args:
        y_true (List): List of true labels.
        y_pred (List): List of predictions.
        identity_test_only (List): List of new identities (only in the testing set).
        new_class (Optional[Union[int, str]], optional): Name of the new class.
            Needed when its type differs from the type of the identities.

    Returns:
        Computed BAKS.
    """

    check_lengths(y_true, y_pred)
    if isinstance(identity_test_only, str):
        raise TypeError("identity_test_only must be a list of identities, not a string.")
    # Need to keep the object type due to mixed arrays
    y_true = np.array(y_true, dtype=object)
    y_pred = np.array(y_pred, dtype=object)
    identity_test_only = np.array(list(identity_test_only), dtype=object)

    # Remove data in identity_test_only
    idx = np.where(~np.isin(y_true, identity_test_only))[0]
    y_true_idx = y_true[idx]
    y_pred_idx = y_pred[idx]
    if len(y_true_idx) == 0:
        return np.nan

    # Check if the remaining types are compatible
    y_true_idx, y_pred_idx, new_class = unify_types(y_true_idx, y_pred_idx, new_class)
    df = pd.DataFrame({"y_true": y_true_idx, "y_pred": y_pred_idx})

    # Compute the balanced accuracy
    accuracy = 0
    for _, df_identity in df.groupby("y_true"):
        accuracy += 1 / df["y_true"].nunique() * np.mean(df_identity["y_pred"] == df_identity["y_true"])
    return accuracy


def BAUS(y_true: list, y_pred: list, identity_test_only: list, new_class: int | str) -> float:
    """Computes BAUS (balanced accuracy on unknown samples).

    It handles only `identity_test_only` because they are unknown identities.

    Args:
        y_true (List): List of true labels.
        y_pred (List): List of predictions.
        identity_test_only (List): List of new identities (only in the testing set).
        new_class (Union[int, str]): Name of the new class.

    Returns:
        Computed BAUS.
    """

    check_lengths(y_true, y_pred)
    if isinstance(identity_test_only, str):
        raise TypeError("identity_test_only must be a list of identities, not a string.")
    # Need to keep the object type due to mixed arrays
    y_true = np.array(y_true, dtype=object)
    y_pred = np.array(y_pred, dtype=object)
    identity_test_only = np.array(list(identity_test_only), dtype=object)

    # Remove data not in identity_test_only
    idx = np.where(np.isin(y_true, identity_test_only))[0]
    y_true_idx = y_true[idx]
    y_pred_idx = y_pred[idx]
    if len(y_true_idx) == 0:
        return np.nan

    # Check if the remaining types are compatible
    y_true_idx, y_pred_idx, new_class = unify_types(y_true_idx, y_pred_idx, new_class)
    df = pd.DataFrame({"y_true": y_true_idx, "y_pred": y_pred_idx})

    # Compute the balanced accuracy
    accuracy = 0
    for _, df_identity in df.groupby("y_true"):
        accuracy += 1 / df["y_true"].nunique() * np.mean(df_identity["y_pred"] == new_class)
    return accuracy


# Counterfactual foreground retrieval scores.


def cfr(recalls: dict[str, float], random_recall: float) -> float:
    """Compute CFR from previously calculated Recall@k values.

    Args:
        recalls (dict): Maps "full" and "foreground" to their Recall@k values
            as fractions in [0, 1]. Other view keys are ignored.
        random_recall (float): Expected random Recall@k for the same queries,
            gallery, k, and retrieval exclusions, as a fraction in [0, 1].

    Returns:
        float: Retrieval performance supported by both full and foreground
        views, in [0, 1]. Returns NaN when random recall is 1 or an input is NaN.
    """
    signal = np.maximum(0, np.minimum(recalls["full"], recalls["foreground"]) - random_recall)
    return float(signal / (1 - random_recall)) if random_recall < 1 else float("nan")


def ssi(recalls: dict[str, float], random_recall: float, *, silhouette_is_shortcut: bool = True) -> float:
    """Compute SSI from previously calculated Recall@k values.

    Args:
        recalls (dict): Maps "full" and "shortcut" to their Recall@k values,
            optionally including "silhouette", as fractions in [0, 1].
        random_recall (float): Expected random Recall@k for the same queries,
            gallery, k, and retrieval exclusions, as a fraction in [0, 1].
        silhouette_is_shortcut (bool): Include silhouette recall when supplied,
            using the larger shortcut/silhouette value. Set False when outline
            is intended identity evidence. Defaults to True.

    Returns:
        float: Shortcut signal relative to full-image signal, in [0, 1]. Returns
        NaN when full-image recall is at or below chance or a used input is NaN.
    """
    shortcut = recalls["shortcut"]
    if silhouette_is_shortcut and "silhouette" in recalls:
        shortcut = np.maximum(shortcut, recalls["silhouette"])
    full_signal = np.maximum(0, recalls["full"] - random_recall)
    shortcut_signal = np.maximum(0, shortcut - random_recall)
    return float(np.minimum(1, shortcut_signal / full_signal)) if full_signal > 0 else float("nan")
