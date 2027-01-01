import unittest
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

from wildlife_datasets import splits
from wildlife_datasets.datasets import IPanda50, MacaqueFaces

from .utils import add_datasets, load_datasets

dataset_names = [IPanda50, MacaqueFaces]

tol = 0.1
datasets = load_datasets(dataset_names)
datasets = add_datasets(datasets)


class TestTimeSplits(unittest.TestCase):
    def test_df(self):
        self.assertEqual(len(datasets), 14)

    def test_unknown(self):
        n_unknown = 0
        for dataset in datasets:
            if sum(dataset.df[dataset.col_label] == "unknown"):
                n_unknown += 1
        self.assertEqual(n_unknown, 4)

    def test_date(self):
        n_date = 0
        for dataset in datasets:
            if "date" in dataset.df.columns:
                n_date += 1
        self.assertEqual(n_date, 8)

    def test_seed(self):
        for dataset in datasets:
            splitter = splits.TimeProportionSplit(col_label=dataset.col_label)
            df = dataset.df
            if "date" in df.columns:
                idx_train, idx_test = splitter.split(df)[0]
                idx_train1, idx_test1 = splitter.resplit_random(df, idx_train, idx_test)
                idx_train2, idx_test2 = splitter.resplit_random(df, idx_train, idx_test)
                self.assertEqual(idx_train1.tolist(), idx_train2.tolist())
                self.assertEqual(idx_test1.tolist(), idx_test2.tolist())

    def test_time_proportion(self):
        for dataset in datasets:
            splitter = splits.TimeProportionSplit(col_label=dataset.col_label)
            df = dataset.df
            if "date" not in df.columns:
                self.assertRaises(ValueError, splitter.split, df)
            else:
                for idx_train, idx_test in splitter.split(df):
                    df_train = df.loc[idx_train]
                    df_test = df.loc[idx_test]

                    split_type = splits.recognize_time_split(df_train, df_test, col_label=dataset.col_label)
                    self.assertEqual(split_type, "time-proportion")

    def test_time_cutoff(self):
        for dataset in datasets:
            df = dataset.df
            if "date" not in df.columns:
                splitter = splits.TimeCutoffSplit(0, col_label=dataset.col_label)
                self.assertRaises(ValueError, splitter.split, df)
            else:
                years = pd.to_datetime(df["date"]).apply(lambda x: x.year)
                splitter = splits.TimeCutoffSplit(max(years), col_label=dataset.col_label)
                for idx_train, idx_test in splitter.split(df):
                    df_train = df.loc[idx_train]
                    df_test = df.loc[idx_test]

                    split_type = splits.recognize_time_split(df_train, df_test, col_label=dataset.col_label)
                    self.assertEqual(split_type, "time-cutoff")

    def test_time_cutoff_all(self):
        for dataset in datasets:
            df = dataset.df
            splitter = splits.TimeCutoffSplitAll(col_label=dataset.col_label)
            if "date" not in df.columns:
                self.assertRaises(ValueError, splitter.split, df)
            else:
                for idx_train, idx_test in splitter.split(df):
                    df_train = df.loc[idx_train]
                    df_test = df.loc[idx_test]

                    split_type = splits.recognize_time_split(df_train, df_test, col_label=dataset.col_label)
                    self.assertEqual(split_type, "time-cutoff")

    def test_resplit_random(self):
        for dataset in datasets:
            df = dataset.df
            splitter = splits.TimeProportionSplit(col_label=dataset.col_label)
            if "date" not in df.columns:
                self.assertRaises(ValueError, splitter.split, df)
            else:
                for idx_train1, idx_test1 in splitter.split(df):
                    idx_train2, idx_test2 = splitter.resplit_random(df, idx_train1, idx_test1)

                    idx1 = list(idx_train1) + list(idx_test1)
                    idx2 = list(idx_train2) + list(idx_test2)
                    df_train1 = df.loc[idx_train1]
                    df_test1 = df.loc[idx_test1]
                    df_train2 = df.loc[idx_train2]
                    df_test2 = df.loc[idx_test2]

                    self.assertEqual(np.sort(idx1).tolist(), np.sort(idx2).tolist())
                    self.assertEqual(set(df_train1[dataset.col_label]), set(df_train2[dataset.col_label]))
                    self.assertEqual(set(df_test1[dataset.col_label]), set(df_test2[dataset.col_label]))
                    for id in set(df_train1[dataset.col_label]):
                        self.assertEqual(
                            len(df_train1[dataset.col_label] == id), len(df_train2[dataset.col_label] == id)
                        )
                    for id in set(df_test1[dataset.col_label]):
                        self.assertEqual(len(df_test1[dataset.col_label] == id), len(df_test2[dataset.col_label] == id))

    def test_resplit_random_keeps_cutoff_samples(self):
        df = pd.DataFrame(
            {"identity": ["A", "A", "A"], "date": ["2022-01-01", "2020-01-01", "2021-01-01"]},
            index=[12, 5, 8],
        )
        splitter = splits.TimeCutoffSplit(2021)
        idx_train, idx_test = splitter.split(df)[0]

        train, test = splitter.resplit_random(df, idx_train, idx_test)

        self.assertCountEqual([*train, *test], [5, 8])

    def test_encounter_proportion(self):
        # No dates, encounters are not sorted and B has only one encounter.
        df = pd.DataFrame(
            {
                "identity": ["A", "A", "A", "A", "A", "A", "B", "B"],
                "encounter_id": [3, 1, 2, 3, 4, 1, 5, 5],
            },
            index=[21, 14, 8, 6, 3, 29, 40, 41],
        )

        idx_train, idx_test = splits.EncounterProportionSplit().split(df)[0]
        self.assertCountEqual(idx_train, [14, 29, 8, 40, 41])
        self.assertCountEqual(idx_test, [21, 6, 3])

        idx_train, idx_test = splits.EncounterProportionSplit(0.75).split(df)[0]
        self.assertCountEqual(idx_train, [14, 29, 8, 21, 6, 40, 41])
        self.assertCountEqual(idx_test, [3])

    def test_encounter_proportion_missing(self):
        # Unknown individuals and missing encounters are ignored, C has no encounter at all.
        df = pd.DataFrame(
            {
                "identity": pd.Categorical(["A", "A", "A", "unknown", "C"]),
                "encounter_id": pd.array([0, 1, None, 2, None], dtype="Int64"),
            },
            index=[10, 11, 12, 13, 14],
        )
        splitter = splits.EncounterProportionSplit()
        with self.assertWarnsRegex(UserWarning, "Removed 2 of 4 images with missing encounter_id"):
            idx_train, idx_test = splitter.split(df)[0]

        self.assertEqual(idx_train.tolist(), [10])
        self.assertEqual(idx_test.tolist(), [11])
        self.assertRaises(ValueError, splitter.split, df.drop(columns="encounter_id"))

    def test_encounter_proportion_same_as_time(self):
        # Encounters numbered by days give the same split as the dates.
        for dataset in datasets:
            df = dataset.df
            if "date" in df.columns:
                days = pd.to_datetime(df["date"]).dt.normalize()
                df_encounter = df.assign(encounter_id=days.rank(method="dense")).drop(columns="date")
                splitter_time = splits.TimeProportionSplit(col_label=dataset.col_label)
                splitter_encounter = splits.EncounterProportionSplit(col_label=dataset.col_label)

                idx_train1, idx_test1 = splitter_time.split(df)[0]
                idx_train2, idx_test2 = splitter_encounter.split(df_encounter)[0]
                self.assertEqual(idx_train1.tolist(), idx_train2.tolist())
                self.assertEqual(idx_test1.tolist(), idx_test2.tolist())

    def test_encounter_proportion_resplit_random(self):
        df = pd.DataFrame(
            {
                "identity": ["A"] * 6 + ["B"] * 5,
                "encounter_id": [0, 0, 0, 0, 1, 1, 2, 3, 3, 4, 4],
            }
        )
        splitter = splits.EncounterProportionSplit()
        idx_train1, idx_test1 = splitter.split(df)[0]
        idx_train2, idx_test2 = splitter.resplit_random(df, idx_train1, idx_test1)

        self.assertCountEqual([*idx_train2, *idx_test2], df.index)
        for idx1, idx2 in [(idx_train1, idx_train2), (idx_test1, idx_test2)]:
            counts1 = df.loc[idx1, "identity"].value_counts().to_dict()
            counts2 = df.loc[idx2, "identity"].value_counts().to_dict()
            self.assertEqual(counts1, counts2)

    def test_clusters_use_features_from_original_rows(self):
        df = pd.DataFrame(
            {
                "identity": ["unknown", "A", "A", "A", "A", "A"],
                "date": ["2020-01-01", "2020-01-02", None, "2020-01-03", "2020-01-04", "2020-01-05"],
            },
            index=[21, 14, 8, 6, 3, 29],
        )
        # Ignore the unknown individual and the missing date along with their features.
        features = np.array([[100.0], [0.0], [99.0], [0.01], [10.0], [10.01]])
        splitter = splits.TimeProportionSplit(0.5)

        with self.assertWarnsRegex(UserWarning, "images with missing date"):
            clusters = splitter.compute_clusters(df, features, eps_min=0.1, eps_max=0.1)

        np.testing.assert_array_equal(clusters, [0, 0, 1, 1])

    def test_reload_clusters_from_cutoff_split(self):
        df = pd.DataFrame(
            {
                "identity": ["A", "A", "A", "unknown", "A", "A", "A", "A"],
                "date": [
                    "2019-01-01",
                    "2020-01-01",
                    "2018-01-01",
                    "2018-01-02",
                    "2018-01-03",
                    None,
                    "2019-01-02",
                    "2019-01-03",
                ],
            },
            index=[33, 8, 15, 49, 5, 86, 41, 12],
        )
        features = np.array([[0.0], [0.02], [3.0], [0.03], [6.0], [0.01], [0.05], [10.0]])
        splitter = splits.TimeCutoffSplit(2019)
        train, test = splitter.split(df)[0]
        with TemporaryDirectory() as folder:
            prefix = f"{folder}/clusters"
            expected = splitter.resplit_by_features(
                df, features, train, prefix, idx_test=test, eps_min=0.1, eps_max=0.1
            )
            clusters = np.load(f"{prefix}.npy")

        # Only 33 and 41 form a cluster within the original split.
        np.testing.assert_array_equal(expected[0], [33, 41])
        full = np.array([0, 0, np.nan, 0, np.nan, 0, 0, np.nan])
        filtered = full[(df["identity"] != "unknown") & df["date"].notna()]
        for labels in (clusters, filtered, full):
            with self.subTest(length=len(labels)):
                actual = splitter.resplit_by_clusters(df, labels, train, idx_test=test)
                np.testing.assert_array_equal(actual[0], expected[0])
                np.testing.assert_array_equal(actual[1], expected[1])
        with self.assertRaises(ValueError):
            splitter.resplit_by_clusters(df, clusters[:-1], train, idx_test=test)

    def test_resplit_features(self):
        n_features = 5
        for dataset in datasets:
            df = dataset.df
            if "date" in df.columns:
                years = pd.to_datetime(df["date"]).apply(lambda x: x.year)
                splitters = [
                    splits.TimeProportionSplit(col_label=dataset.col_label),
                    splits.TimeCutoffSplit(max(years), col_label=dataset.col_label),
                ]
                for splitter in splitters:
                    features = np.random.randn(len(df), n_features)
                    for idx_train1, idx_test1 in splitter.split(df):
                        idx_train2, idx_test2 = splitter.resplit_by_features(df, features, idx_train1)

                        idx1 = list(idx_train1) + list(idx_test1)
                        idx2 = list(idx_train2) + list(idx_test2)
                        df_train1 = df.loc[idx_train1]
                        df_test1 = df.loc[idx_test1]
                        df_train2 = df.loc[idx_train2]
                        df_test2 = df.loc[idx_test2]

                        self.assertEqual(np.sort(idx1).tolist(), np.sort(idx2).tolist())
                        self.assertEqual(set(df_train1[dataset.col_label]), set(df_train2[dataset.col_label]))
                        self.assertEqual(set(df_test1[dataset.col_label]), set(df_test2[dataset.col_label]))
                        for id in set(df_train1[dataset.col_label]):
                            self.assertEqual(
                                len(df_train1[dataset.col_label] == id), len(df_train2[dataset.col_label] == id)
                            )
                        for id in set(df_test1[dataset.col_label]):
                            self.assertEqual(
                                len(df_test1[dataset.col_label] == id), len(df_test2[dataset.col_label] == id)
                            )


if __name__ == "__main__":
    unittest.main()
