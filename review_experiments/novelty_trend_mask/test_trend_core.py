"""Small synthetic checks for the label boundary and masked text contract."""

import unittest

import numpy as np

from trend_core import (ADVANTAGE, DISADVANTAGE, UNDEFINED,
                        auxiliary_date_split, balance_ratio, example_index,
                        masked_texts, trend_labels)


class TrendCoreTests(unittest.TestCase):
    def test_ratio_and_undefined_zero_zero(self):
        value = balance_ratio([0, 1, 2, 3], [0, 1, 0, 4])
        self.assertTrue(np.isnan(value[0]))
        np.testing.assert_allclose(value[1:], [0, 1, 1 / 5])
        with self.assertRaises(ValueError):
            balance_ratio([-1], [0])

    def test_training_only_macro_and_station_labels(self):
        # Last day is undefined everywhere; station 1 has no previous ratio
        # on day 1. Macro uses summed counts, not station-label majority vote.
        ds = np.array([
            [[1, 1], [0, 0]],
            [[2, 1], [1, 0]],
            [[4, 2], [1, 1]],
            [[0, 0], [0, 0]],
        ], dtype=float)
        macro, station = trend_labels(ds)
        np.testing.assert_array_equal(macro, [UNDEFINED, DISADVANTAGE, ADVANTAGE, UNDEFINED])
        np.testing.assert_array_equal(station, [
            [UNDEFINED, UNDEFINED],
            [DISADVANTAGE, UNDEFINED],
            [ADVANTAGE, ADVANTAGE],
            [UNDEFINED, UNDEFINED],
        ])
        self.assertEqual(example_index(macro, station, [1, 2, 3]), [
            ("macro", 1, -1, DISADVANTAGE), ("station", 1, 0, DISADVANTAGE),
            ("macro", 2, -1, ADVANTAGE), ("station", 2, 0, ADVANTAGE),
            ("station", 2, 1, ADVANTAGE),
        ])

    def test_calendar_date_holdout_stays_inside_training_cutoff(self):
        train, holdout = auxiliary_date_split(train_end=12, holdout_fraction=0.1)
        np.testing.assert_array_equal(train, np.arange(1, 10))
        np.testing.assert_array_equal(holdout, [10, 11])
        self.assertLess(holdout.max(), 12)
        with self.assertRaises(ValueError):
            auxiliary_date_split(3)

    def test_masked_texts_one_token_and_indices(self):
        payload = {
            "daily_texts": ["新闻A", ""],
            "unique_point_texts": ["", "事件1"],
            "point_text_indices": np.array([[0, 1], [1, 0]]),
        }
        daily, point, indices = masked_texts(payload, "[MASK]")
        self.assertEqual(daily[0], "今日的[MASK]信息：新闻A")
        self.assertEqual(point[1], "该站点的[MASK]信息：事件1")
        self.assertTrue(all(text.count("[MASK]") == 1 for text in daily + point))
        np.testing.assert_array_equal(indices, payload["point_text_indices"])
        payload["daily_texts"][0] = "用户输入[MASK]"
        with self.assertRaises(ValueError):
            masked_texts(payload, "[MASK]")


if __name__ == "__main__":
    unittest.main()
