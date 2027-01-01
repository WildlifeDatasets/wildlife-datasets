import unittest
from collections.abc import Iterable

import numpy as np

from wildlife_datasets import metrics

tol = 0.000001

y_true1 = [1, 1, 2, 3, 3]
y_pred1 = [1, 1, 2, 3, 1]

y_true2 = [1, 1, 2, 3, 3]
y_pred2 = [1, 1, 2, 3, 4]

y_true_rank1 = 1
y_pred_rank1 = [1, 2, 2]

y_true_rank2 = 2
y_pred_rank2 = [1, 2, 2]

encoder1 = {1: "a", 2: "b", 3: "c", 4: "d"}
encoder2 = {1: "new", 2: 2, 3: 3, 4: 4}
encoder3 = {1: 0, 2: "b", 3: "c", 4: "d"}


def encode(y, encoder):
    if isinstance(y, Iterable):
        return [encoder[x] for x in y]
    else:
        return encoder[y]


def macro_f1(ps, rs):
    return np.mean([0 if (p, r) == (0, 0) else 2 * p * r / (p + r) for (p, r) in zip(ps, rs)])


class TestEvaluation(unittest.TestCase):
    def test_accuracy1(self):
        expected_value = 4 / 5
        metric = metrics.accuracy
        y_true_basis = y_true1
        y_pred_basis = y_pred1

        y_true = y_true_basis
        y_pred = y_pred_basis
        self.assertAlmostEqual(metric(y_true, y_pred), expected_value, delta=tol)

        y_true = encode(y_true_basis, encoder1)
        y_pred = encode(y_pred_basis, encoder1)
        self.assertAlmostEqual(metric(y_true, y_pred), expected_value, delta=tol)

        y_true = encode(y_true_basis, encoder2)
        y_pred = encode(y_pred_basis, encoder2)
        self.assertRaises(ValueError, metric, y_true, y_pred)
        self.assertAlmostEqual(metric(y_true, y_pred, new_class="new"), expected_value, delta=tol)

        y_true = encode(y_true_basis, encoder3)
        y_pred = encode(y_pred_basis, encoder3)
        self.assertRaises(ValueError, metric, y_true, y_pred)
        self.assertAlmostEqual(metric(y_true, y_pred, new_class=0), expected_value, delta=tol)

    def test_accuracy2(self):
        expected_value = 4 / 5
        metric = metrics.accuracy
        y_true_basis = y_true2
        y_pred_basis = y_pred2

        y_true = y_true_basis
        y_pred = y_pred_basis
        self.assertAlmostEqual(metric(y_true, y_pred), expected_value, delta=tol)

        y_true = encode(y_true_basis, encoder1)
        y_pred = encode(y_pred_basis, encoder1)
        self.assertAlmostEqual(metric(y_true, y_pred), expected_value, delta=tol)

        y_true = encode(y_true_basis, encoder2)
        y_pred = encode(y_pred_basis, encoder2)
        self.assertRaises(ValueError, metric, y_true, y_pred)
        self.assertAlmostEqual(metric(y_true, y_pred, new_class="new"), expected_value, delta=tol)

        y_true = encode(y_true_basis, encoder3)
        y_pred = encode(y_pred_basis, encoder3)
        self.assertRaises(ValueError, metric, y_true, y_pred)
        self.assertAlmostEqual(metric(y_true, y_pred, new_class=0), expected_value, delta=tol)

    def test_balanced_accuracy1(self):
        expected_value = 5 / 6
        metric = metrics.balanced_accuracy
        y_true_basis = y_true1
        y_pred_basis = y_pred1

        y_true = y_true_basis
        y_pred = y_pred_basis
        self.assertAlmostEqual(metric(y_true, y_pred), expected_value, delta=tol)

        y_true = encode(y_true_basis, encoder1)
        y_pred = encode(y_pred_basis, encoder1)
        self.assertAlmostEqual(metric(y_true, y_pred), expected_value, delta=tol)

        y_true = encode(y_true_basis, encoder2)
        y_pred = encode(y_pred_basis, encoder2)
        self.assertRaises(ValueError, metric, y_true, y_pred)
        self.assertAlmostEqual(metric(y_true, y_pred, new_class="new"), expected_value, delta=tol)

        y_true = encode(y_true_basis, encoder3)
        y_pred = encode(y_pred_basis, encoder3)
        self.assertRaises(ValueError, metric, y_true, y_pred)
        self.assertAlmostEqual(metric(y_true, y_pred, new_class=0), expected_value, delta=tol)

    def test_balanced_accuracy2(self):
        expected_value = 5 / 6
        metric = metrics.balanced_accuracy
        y_true_basis = y_true2
        y_pred_basis = y_pred2

        y_true = y_true_basis
        y_pred = y_pred_basis
        self.assertAlmostEqual(metric(y_true, y_pred), expected_value, delta=tol)

        y_true = encode(y_true_basis, encoder1)
        y_pred = encode(y_pred_basis, encoder1)
        self.assertAlmostEqual(metric(y_true, y_pred), expected_value, delta=tol)

        y_true = encode(y_true_basis, encoder2)
        y_pred = encode(y_pred_basis, encoder2)
        self.assertRaises(ValueError, metric, y_true, y_pred)
        self.assertAlmostEqual(metric(y_true, y_pred, new_class="new"), expected_value, delta=tol)

        y_true = encode(y_true_basis, encoder3)
        y_pred = encode(y_pred_basis, encoder3)
        self.assertRaises(ValueError, metric, y_true, y_pred)
        self.assertAlmostEqual(metric(y_true, y_pred, new_class=0), expected_value, delta=tol)

    def test_class_average_accuracy1(self):
        expected_value = 13 / 15
        metric = metrics.class_average_accuracy
        y_true_basis = y_true1
        y_pred_basis = y_pred1

        y_true = y_true_basis
        y_pred = y_pred_basis
        self.assertAlmostEqual(metric(y_true, y_pred), expected_value, delta=tol)

        y_true = encode(y_true_basis, encoder1)
        y_pred = encode(y_pred_basis, encoder1)
        self.assertAlmostEqual(metric(y_true, y_pred), expected_value, delta=tol)

        y_true = encode(y_true_basis, encoder2)
        y_pred = encode(y_pred1, encoder2)
        self.assertRaises(ValueError, metric, y_true, y_pred)
        self.assertAlmostEqual(metric(y_true, y_pred, new_class="new"), expected_value, delta=tol)

        y_true = encode(y_true_basis, encoder3)
        y_pred = encode(y_pred_basis, encoder3)
        self.assertRaises(ValueError, metric, y_true, y_pred)
        self.assertAlmostEqual(metric(y_true, y_pred, new_class=0), expected_value, delta=tol)

    def test_class_average_accuracy2(self):
        expected_value = 9 / 10
        metric = metrics.class_average_accuracy
        y_true_basis = y_true2
        y_pred_basis = y_pred2

        y_true = y_true_basis
        y_pred = y_pred_basis
        self.assertAlmostEqual(metric(y_true, y_pred), expected_value, delta=tol)

        y_true = encode(y_true_basis, encoder1)
        y_pred = encode(y_pred_basis, encoder1)
        self.assertAlmostEqual(metric(y_true, y_pred), expected_value, delta=tol)

        y_true = encode(y_true_basis, encoder2)
        y_pred = encode(y_pred_basis, encoder2)
        self.assertRaises(ValueError, metric, y_true, y_pred)
        self.assertAlmostEqual(metric(y_true, y_pred, new_class="new"), expected_value, delta=tol)

        y_true = encode(y_true_basis, encoder3)
        y_pred = encode(y_pred_basis, encoder3)
        self.assertRaises(ValueError, metric, y_true, y_pred)
        self.assertAlmostEqual(metric(y_true, y_pred, new_class=0), expected_value, delta=tol)

    def test_precision1(self):
        expected_value = 8 / 9
        metric = metrics.precision
        y_true_basis = y_true1
        y_pred_basis = y_pred1

        y_true = y_true_basis
        y_pred = y_pred_basis
        self.assertAlmostEqual(metric(y_true, y_pred), expected_value, delta=tol)

        y_true = encode(y_true_basis, encoder1)
        y_pred = encode(y_pred_basis, encoder1)
        self.assertAlmostEqual(metric(y_true, y_pred), expected_value, delta=tol)

        y_true = encode(y_true_basis, encoder2)
        y_pred = encode(y_pred_basis, encoder2)
        self.assertRaises(ValueError, metric, y_true, y_pred)
        self.assertAlmostEqual(metric(y_true, y_pred, new_class="new"), expected_value, delta=tol)

        y_true = encode(y_true_basis, encoder3)
        y_pred = encode(y_pred_basis, encoder3)
        self.assertRaises(ValueError, metric, y_true, y_pred)
        self.assertAlmostEqual(metric(y_true, y_pred, new_class=0), expected_value, delta=tol)

    def test_precision2(self):
        expected_value = 3 / 4
        metric = metrics.precision
        y_true_basis = y_true2
        y_pred_basis = y_pred2

        y_true = y_true_basis
        y_pred = y_pred_basis
        self.assertAlmostEqual(metric(y_true, y_pred), expected_value, delta=tol)

        y_true = encode(y_true_basis, encoder1)
        y_pred = encode(y_pred_basis, encoder1)
        self.assertAlmostEqual(metric(y_true, y_pred), expected_value, delta=tol)

        y_true = encode(y_true_basis, encoder2)
        y_pred = encode(y_pred_basis, encoder2)
        self.assertRaises(ValueError, metric, y_true, y_pred)
        self.assertAlmostEqual(metric(y_true, y_pred, new_class="new"), expected_value, delta=tol)

        y_true = encode(y_true_basis, encoder3)
        y_pred = encode(y_pred_basis, encoder3)
        self.assertRaises(ValueError, metric, y_true, y_pred)
        self.assertAlmostEqual(metric(y_true, y_pred, new_class=0), expected_value, delta=tol)

    def test_recall1(self):
        expected_value = 5 / 6
        metric = metrics.recall
        y_true_basis = y_true1
        y_pred_basis = y_pred1

        y_true = y_true_basis
        y_pred = y_pred_basis
        self.assertAlmostEqual(metric(y_true, y_pred), expected_value, delta=tol)
        self.assertAlmostEqual(metric(y_true, y_pred, ignore_empty=True), expected_value, delta=tol)

        y_true = encode(y_true_basis, encoder1)
        y_pred = encode(y_pred_basis, encoder1)
        self.assertAlmostEqual(metric(y_true, y_pred), expected_value, delta=tol)
        self.assertAlmostEqual(metric(y_true, y_pred, ignore_empty=True), expected_value, delta=tol)

        y_true = encode(y_true_basis, encoder2)
        y_pred = encode(y_pred_basis, encoder2)
        self.assertRaises(ValueError, metric, y_true, y_pred)
        self.assertRaises(ValueError, metric, y_true, y_pred, ignore_empty=True)
        self.assertAlmostEqual(metric(y_true, y_pred, new_class="new"), expected_value, delta=tol)
        self.assertAlmostEqual(metric(y_true, y_pred, new_class="new", ignore_empty=True), expected_value, delta=tol)

        y_true = encode(y_true_basis, encoder3)
        y_pred = encode(y_pred_basis, encoder3)
        self.assertRaises(ValueError, metric, y_true, y_pred)
        self.assertRaises(ValueError, metric, y_true, y_pred, ignore_empty=True)
        self.assertAlmostEqual(metric(y_true, y_pred, new_class=0), expected_value, delta=tol)
        self.assertAlmostEqual(metric(y_true, y_pred, new_class=0, ignore_empty=True), expected_value, delta=tol)

    def test_recall2(self):
        expected_value = 5 / 8
        expected_value_mod = 5 / 6
        metric = metrics.recall
        y_true_basis = y_true2
        y_pred_basis = y_pred2

        y_true = y_true_basis
        y_pred = y_pred_basis
        self.assertAlmostEqual(metric(y_true, y_pred), expected_value, delta=tol)
        self.assertAlmostEqual(metric(y_true, y_pred, ignore_empty=True), expected_value_mod, delta=tol)

        y_true = encode(y_true_basis, encoder1)
        y_pred = encode(y_pred_basis, encoder1)
        self.assertAlmostEqual(metric(y_true, y_pred), expected_value, delta=tol)
        self.assertAlmostEqual(metric(y_true, y_pred, ignore_empty=True), expected_value_mod, delta=tol)

        y_true = encode(y_true_basis, encoder2)
        y_pred = encode(y_pred_basis, encoder2)
        self.assertRaises(ValueError, metric, y_true, y_pred)
        self.assertRaises(ValueError, metric, y_true, y_pred, ignore_empty=True)
        self.assertAlmostEqual(metric(y_true, y_pred, new_class="new"), expected_value, delta=tol)
        self.assertAlmostEqual(
            metric(y_true, y_pred, new_class="new", ignore_empty=True), expected_value_mod, delta=tol
        )

        y_true = encode(y_true_basis, encoder3)
        y_pred = encode(y_pred_basis, encoder3)
        self.assertRaises(ValueError, metric, y_true, y_pred)
        self.assertRaises(ValueError, metric, y_true, y_pred, ignore_empty=True)
        self.assertAlmostEqual(metric(y_true, y_pred, new_class=0), expected_value, delta=tol)
        self.assertAlmostEqual(metric(y_true, y_pred, new_class=0, ignore_empty=True), expected_value_mod, delta=tol)

    def test_f11(self):
        expected_value = macro_f1([2 / 3, 1 / 1, 1 / 1], [2 / 2, 1 / 1, 1 / 2])
        metric = metrics.f1
        y_true_basis = y_true1
        y_pred_basis = y_pred1

        y_true = y_true_basis
        y_pred = y_pred_basis
        self.assertAlmostEqual(metric(y_true, y_pred), expected_value, delta=tol)

        y_true = encode(y_true_basis, encoder1)
        y_pred = encode(y_pred_basis, encoder1)
        self.assertAlmostEqual(metric(y_true, y_pred), expected_value, delta=tol)

        y_true = encode(y_true_basis, encoder2)
        y_pred = encode(y_pred_basis, encoder2)
        self.assertRaises(ValueError, metric, y_true, y_pred)
        self.assertAlmostEqual(metric(y_true, y_pred, new_class="new"), expected_value, delta=tol)

        y_true = encode(y_true_basis, encoder3)
        y_pred = encode(y_pred_basis, encoder3)
        self.assertRaises(ValueError, metric, y_true, y_pred)
        self.assertAlmostEqual(metric(y_true, y_pred, new_class=0), expected_value, delta=tol)

    def test_f12(self):
        expected_value = macro_f1([2 / 2, 1 / 1, 1 / 1, 0 / 1], [2 / 2, 1 / 1, 1 / 2, 0])
        metric = metrics.f1
        y_true_basis = y_true2
        y_pred_basis = y_pred2

        y_true = y_true_basis
        y_pred = y_pred_basis
        self.assertAlmostEqual(metric(y_true, y_pred), expected_value, delta=tol)

        y_true = encode(y_true_basis, encoder1)
        y_pred = encode(y_pred_basis, encoder1)
        self.assertAlmostEqual(metric(y_true, y_pred), expected_value, delta=tol)

        y_true = encode(y_true_basis, encoder2)
        y_pred = encode(y_pred_basis, encoder2)
        self.assertRaises(ValueError, metric, y_true, y_pred)
        self.assertAlmostEqual(metric(y_true, y_pred, new_class="new"), expected_value, delta=tol)

        y_true = encode(y_true_basis, encoder3)
        y_pred = encode(y_pred_basis, encoder3)
        self.assertRaises(ValueError, metric, y_true, y_pred)
        self.assertAlmostEqual(metric(y_true, y_pred, new_class=0), expected_value, delta=tol)

    def test_normalized_accuracy1(self):
        expected_value1 = 2 / 3
        expected_value2 = 1
        metric = metrics.normalized_accuracy
        y_true_basis = y_true1
        y_pred_basis = y_pred1

        y_true = y_true_basis
        y_pred = y_pred_basis
        self.assertRaises(TypeError, metric, y_true, y_pred)
        self.assertRaises(TypeError, metric, y_true, y_pred, 1)
        for mu in np.arange(0, 1, step=0.2):
            self.assertAlmostEqual(
                metric(y_true, y_pred, 1, mu), mu * expected_value1 + (1 - mu) * expected_value2, delta=tol
            )

        y_true = encode(y_true_basis, encoder1)
        y_pred = encode(y_pred_basis, encoder1)
        self.assertRaises(TypeError, metric, y_true, y_pred)
        self.assertRaises(TypeError, metric, y_true, y_pred, 1)
        for mu in np.arange(0, 1, step=0.2):
            self.assertAlmostEqual(
                metric(y_true, y_pred, "a", mu), mu * expected_value1 + (1 - mu) * expected_value2, delta=tol
            )

    def test_auc_roc_new_class_integer_scores(self):
        y_true = ["new", "new", "a", "b"]
        for scores in (np.array([0, 0, 1, 2], dtype=np.uint8), np.array([-128, -128, 0, 1], dtype=np.int8)):
            with self.subTest(dtype=scores.dtype):
                self.assertEqual(metrics.auc_roc_new_class(y_true, scores, "new"), 1.0)

        self.assertEqual(metrics.auc_roc_new_class(y_true, [0.0, 0.5, 0.5, 1.0], "new"), 0.875)

    def test_average_precision1(self):
        expected_value = 1
        metric = metrics.average_precision
        y_true_basis = y_true_rank1
        y_pred_basis = y_pred_rank1

        y_true = y_true_basis
        y_pred = y_pred_basis
        self.assertAlmostEqual(metric(y_true, y_pred), expected_value, delta=tol)

        y_true = encode(y_true_basis, encoder1)
        y_pred = encode(y_pred_basis, encoder1)
        self.assertAlmostEqual(metric(y_true, y_pred), expected_value, delta=tol)

    def test_average_precision2(self):
        expected_value = 7 / 12
        metric = metrics.average_precision
        y_true_basis = y_true_rank2
        y_pred_basis = y_pred_rank2

        y_true = y_true_basis
        y_pred = y_pred_basis
        self.assertAlmostEqual(metric(y_true, y_pred), expected_value, delta=tol)

        y_true = encode(y_true_basis, encoder1)
        y_pred = encode(y_pred_basis, encoder1)
        self.assertAlmostEqual(metric(y_true, y_pred), expected_value, delta=tol)

    def test_mean_average_precision1(self):
        expected_value = (1 + 7 / 12) / 2
        metric = metrics.mean_average_precision
        y_true_basis = [y_true_rank1, y_true_rank2]
        y_pred_basis = [y_pred_rank1, y_pred_rank2]

        y_true = y_true_basis
        y_pred = y_pred_basis
        self.assertAlmostEqual(metric(y_true, y_pred), expected_value, delta=tol)

    def test_baks(self):
        identity_test_only = [[], [4], [1], [1, 2], [1, 3], [1, 2, 3]]
        expected_values = [5 / 6, 5 / 6, 3 / 4, 1 / 2, 1, np.nan]
        metric = metrics.BAKS
        y_true_basis = y_true1
        y_pred_basis = y_pred1

        for id_test_only, expected_value in zip(identity_test_only, expected_values):
            y_true = y_true_basis
            y_pred = y_pred_basis
            if id_test_only == [1, 2, 3]:
                np.testing.assert_equal(metric(y_true, y_pred, id_test_only), expected_value)
            else:
                self.assertAlmostEqual(metric(y_true, y_pred, id_test_only), expected_value, delta=tol)
                self.assertAlmostEqual(metric(np.array(y_true), y_pred, id_test_only), expected_value, delta=tol)
                self.assertAlmostEqual(metric(y_true, np.array(y_pred), id_test_only), expected_value, delta=tol)
                self.assertAlmostEqual(metric(y_true, y_pred, np.array(id_test_only)), expected_value, delta=tol)

        for id_test_only, expected_value in zip(identity_test_only, expected_values):
            y_true = encode(y_true_basis, encoder1)
            y_pred = encode(y_pred_basis, encoder1)
            if id_test_only == [1, 2, 3]:
                id_test_only = encode(id_test_only, encoder1)
                np.testing.assert_equal(metric(y_true, y_pred, id_test_only), expected_value)
            else:
                id_test_only = encode(id_test_only, encoder1)
                self.assertAlmostEqual(metric(y_true, y_pred, id_test_only), expected_value, delta=tol)

        for id_test_only, expected_value in zip(identity_test_only, expected_values):
            # The case [1, 3] is actually ok because the mixed labels are removed
            y_true = encode(y_true_basis, encoder2)
            y_pred = encode(y_pred_basis, encoder2)
            if id_test_only == [1, 2, 3]:
                id_test_only = encode(id_test_only, encoder2)
                np.testing.assert_equal(metric(y_true, y_pred, id_test_only), expected_value)
            elif id_test_only != [1, 3]:
                id_test_only = encode(id_test_only, encoder2)
                self.assertRaises(ValueError, metric, y_true, y_pred, id_test_only)

        for id_test_only, expected_value in zip(identity_test_only, expected_values):
            # The last case is actually ok because the mixed labels are removed
            y_true = encode(y_true_basis, encoder3)
            y_pred = encode(y_pred_basis, encoder3)
            if id_test_only == [1, 2, 3]:
                id_test_only = encode(id_test_only, encoder3)
                np.testing.assert_equal(metric(y_true, y_pred, id_test_only), expected_value)
            elif id_test_only != [1, 3]:
                id_test_only = encode(id_test_only, encoder3)
                self.assertRaises(ValueError, metric, y_true, y_pred, id_test_only)

    def test_baus(self):
        identity_test_only = [[], [4], [1], [1, 2], [1, 3], [1, 2, 3]]
        expected_values = [np.nan, np.nan, 1, 1 / 2, 3 / 4, 1 / 2]
        new_class_basis = 1
        metric = metrics.BAUS
        y_true_basis = y_true1
        y_pred_basis = y_pred1

        for id_test_only, expected_value in zip(identity_test_only, expected_values):
            y_true = y_true_basis
            y_pred = y_pred_basis
            new_class = new_class_basis
            if id_test_only == [] or id_test_only == [4]:
                np.testing.assert_equal(metric(y_true, y_pred, id_test_only, new_class), expected_value)
            else:
                self.assertAlmostEqual(metric(y_true, y_pred, id_test_only, new_class), expected_value, delta=tol)
                self.assertAlmostEqual(
                    metric(np.array(y_true), y_pred, id_test_only, new_class), expected_value, delta=tol
                )
                self.assertAlmostEqual(
                    metric(y_true, np.array(y_pred), id_test_only, new_class), expected_value, delta=tol
                )
                self.assertAlmostEqual(
                    metric(y_true, y_pred, np.array(id_test_only), new_class), expected_value, delta=tol
                )

        for id_test_only, expected_value in zip(identity_test_only, expected_values):
            y_true = encode(y_true_basis, encoder1)
            y_pred = encode(y_pred_basis, encoder1)
            new_class = encode(new_class_basis, encoder1)
            if id_test_only == [] or id_test_only == [4]:
                id_test_only = encode(id_test_only, encoder1)
                np.testing.assert_equal(metric(y_true, y_pred, id_test_only, new_class), expected_value)
            else:
                id_test_only = encode(id_test_only, encoder1)
                self.assertAlmostEqual(metric(y_true, y_pred, id_test_only, new_class), expected_value, delta=tol)

    def test_balanced_accuracies_weight_each_identity_equally(self):
        y_true = [1, 1, 1, 2, 3, 4, 4, 4]
        y_pred = [1, 1, 5, 5, "new", 1, 1, "new"]
        unknown = {3, 4}

        self.assertAlmostEqual(metrics.balanced_accuracy(y_true, y_pred, "new"), (2 / 3 + 0 + 0 + 0) / 4)
        self.assertAlmostEqual(metrics.BAKS(y_true, y_pred, unknown, "new"), (2 / 3 + 0) / 2)
        self.assertAlmostEqual(metrics.BAUS(y_true, y_pred, unknown, "new"), (1 + 1 / 3) / 2)

    def test_identity_test_only_set(self):
        y_true = ["a", "a", "b", "c", "d"]
        y_pred = ["a", "b", "b", "new", "a"]

        self.assertAlmostEqual(metrics.BAKS(y_true, y_pred, {"c", "d"}), 3 / 4, delta=tol)
        self.assertAlmostEqual(metrics.BAUS(y_true, y_pred, {"c", "d"}, "new"), 1 / 2, delta=tol)

    def test_identity_test_only_string(self):
        y_true = ["a", "a", "b", "c1"]
        y_pred = ["a", "b", "b", "new"]

        with self.assertRaisesRegex(TypeError, "not a string"):
            metrics.BAKS(y_true, y_pred, "c1")
        with self.assertRaisesRegex(TypeError, "not a string"):
            metrics.BAUS(y_true, y_pred, "c1", "new")

    def test_baks_new_class(self):
        y_true = [1, 1, 2, 3]
        y_pred = [1, "new", 2, "new"]
        self.assertRaises(ValueError, metrics.BAKS, y_true, y_pred, [3])
        self.assertAlmostEqual(metrics.BAKS(y_true, y_pred, [3], new_class="new"), 3 / 4, delta=tol)

        y_true = ["a", "a", "b", "c"]
        y_pred = ["a", -1, "b", -1]
        self.assertRaises(ValueError, metrics.BAKS, y_true, y_pred, ["c"])
        self.assertAlmostEqual(metrics.BAKS(y_true, y_pred, ["c"], new_class=-1), 3 / 4, delta=tol)

    def test_numpy_integer_new_class(self):
        y_true = ["a", "b", "c", -1, -1]
        y_pred = ["a", "b", -1, -1, "a"]
        y_score = [0.9, 0.8, 0.7, 0.1, 0.2]

        for new_class in (-1, np.int64(-1), np.int32(-1)):
            with self.subTest(type=type(new_class)):
                self.assertAlmostEqual(metrics.accuracy_known_samples(y_true, y_pred, new_class), 2 / 3, delta=tol)
                self.assertAlmostEqual(metrics.accuracy_unknown_samples(y_true, y_pred, new_class), 1 / 2, delta=tol)
                self.assertAlmostEqual(metrics.auc_roc_new_class(y_true, y_score, new_class), 1, delta=tol)

    def test_different_lengths(self):
        y_long = ["a", "b", "a", "new"]
        y_short = ["a"]
        rank_long = [["a", "b"], ["b", "a"], ["a", "b"], ["a", "b"]]
        rank_short = [["a", "b"]]
        message = "same length"

        for y_true, y_pred in ((y_long, y_short), (y_short, y_long)):
            with self.subTest(n_true=len(y_true), n_pred=len(y_pred)):
                with self.assertRaisesRegex(ValueError, message):
                    metrics.accuracy(y_true, y_pred)
                with self.assertRaisesRegex(ValueError, message):
                    metrics.accuracy_known_samples(y_true, y_pred, "new")
                with self.assertRaisesRegex(ValueError, message):
                    metrics.accuracy_unknown_samples(y_true, y_pred, "new")
                with self.assertRaisesRegex(ValueError, message):
                    metrics.normalized_accuracy(y_true, y_pred, "new", 0.5)
                with self.assertRaisesRegex(ValueError, message):
                    metrics.BAKS(y_true, y_pred, ["b"])
                with self.assertRaisesRegex(ValueError, message):
                    metrics.BAUS(y_true, y_pred, ["b"], "new")

        for y_true, y_pred in ((y_long, rank_short), (y_short, rank_long)):
            with self.subTest(n_true=len(y_true), n_rankings=len(y_pred)):
                with self.assertRaisesRegex(ValueError, message):
                    metrics.mean_average_precision(y_true, y_pred)


if __name__ == "__main__":
    unittest.main()
