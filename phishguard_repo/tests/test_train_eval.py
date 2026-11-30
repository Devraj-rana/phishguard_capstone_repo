import unittest

import numpy as np

from src.train_eval import compute_metrics, stratified_group_kfold


class StratifiedGroupKFoldTests(unittest.TestCase):
    def test_groups_do_not_leak_and_each_fold_has_both_classes(self):
        y = np.repeat([0, 1], 20)
        groups = np.array(
            [f"legit-{i // 2}" for i in range(20)]
            + [f"phish-{i // 2}" for i in range(20)]
        )

        splits = stratified_group_kfold(y, groups, k=5, seed=42)

        self.assertEqual(len(splits), 5)
        for train_indices, test_indices in splits:
            self.assertEqual(set(y[test_indices]), {0, 1})
            self.assertFalse(set(groups[train_indices]) & set(groups[test_indices]))

    def test_rejects_too_few_groups_per_class(self):
        y = np.array([0, 0, 1, 1])
        groups = np.array(["legit", "legit", "phish", "phish"])

        with self.assertRaises(ValueError):
            stratified_group_kfold(y, groups, k=2)

    def test_rejects_groups_spanning_classes(self):
        y = np.array([0, 1, 0, 1])
        groups = np.array(["shared", "shared", "other-legit", "other-phish"])

        with self.assertRaises(ValueError):
            stratified_group_kfold(y, groups, k=2)


class ComputeMetricsTests(unittest.TestCase):
    def test_roc_auc_averages_tied_ranks(self):
        y = np.array([0, 1, 0, 1])
        probabilities = np.array([0.1, 0.5, 0.5, 0.9])

        metrics = compute_metrics(y, probabilities)

        self.assertEqual(metrics["roc_auc"], 0.875)


if __name__ == "__main__":
    unittest.main()
