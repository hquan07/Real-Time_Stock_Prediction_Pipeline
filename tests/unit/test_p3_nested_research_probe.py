"""Nested probe chooses parameters without reading an outer validation label."""

import unittest

import numpy as np
import pandas as pd

from scripts.p3_nested_research_probe import evaluate_probe


class NestedResearchProbeTest(unittest.TestCase):
    def test_outer_validation_labels_do_not_select_the_first_fold_model(self):
        dates = pd.date_range("2026-01-05", periods=210, freq="B", tz="UTC")
        rows = []
        for index, day in enumerate(dates[:-1]):
            for symbol, offset in (("AAA", 0.0), ("BBB", 0.5)):
                close = 100 + offset + 0.2 * index + np.sin(index / 3)
                rows.append({
                    "ticker": symbol, "date": day, "target_session": dates[index + 1],
                    "log_return": 0.01 * np.sin(index / 4) + offset * 0.001,
                    "ma_5": close - 0.1, "ma_10": close - 0.2,
                    "volatility_10": 0.01 + 0.001 * np.sin(index / 7),
                    "close_lag_1": close - 0.2, "close_lag_5": close - 1.0,
                    "close_lag_10": close - 2.0,
                    "target_return": 0.003 * np.cos(index / 8) + offset * 0.0001,
                })
        features = pd.DataFrame(rows)
        holdout = (dates[-1] + pd.Timedelta(days=1)).date().isoformat()
        original = evaluate_probe(features, holdout_first_session=holdout)
        first = original["folds"][0]
        self.assertEqual(len(original["folds"]), 5)
        self.assertTrue(all(fold["train_last_target_session"] <
                            fold["validation_first_session"] for fold in original["folds"]))
        self.assertTrue(all(fold["validation_last_session"] < holdout
                            for fold in original["folds"]))

        changed = features.copy()
        in_first_validation = changed["date"].between(
            pd.Timestamp(first["validation_first_session"], tz="UTC"),
            pd.Timestamp(first["validation_last_session"], tz="UTC"),
        )
        changed.loc[in_first_validation, "target_return"] += 1.0
        rerun = evaluate_probe(changed, holdout_first_session=holdout)["folds"][0]
        self.assertEqual(first["chosen"], rerun["chosen"])
        self.assertEqual(first["inner"], rerun["inner"])
        self.assertNotEqual(first["probe_rmse"], rerun["probe_rmse"])
