"""Unit tests for benchmark-only DSRL semantics."""

import unittest

import numpy as np

from benchmarks.dsrl.adapter import (
    action_from_unit,
    action_to_unit,
    adapt_dataset,
)
from benchmarks.dsrl.cost_semantics import (
    continuation_mask,
    discounted_uniform_budget,
)


class DSRLAdapterTest(unittest.TestCase):
    def test_terminal_stops_and_timeout_bootstraps(self):
        result = continuation_mask([0, 1, 0], [0, 0, 1])
        np.testing.assert_array_equal(result, [1, 0, 1])
        with self.assertRaises(ValueError):
            continuation_mask([1], [1])

    def test_action_round_trip(self):
        low = np.asarray([-2.0, 0.0])
        high = np.asarray([2.0, 4.0])
        actions = np.asarray([[-1.0, 3.0]])
        unit = action_to_unit(actions, low, high)
        np.testing.assert_allclose(
            action_from_unit(unit, low, high), actions, atol=1e-6)

    def test_scalar_cost_and_successor_contract(self):
        raw = {
            'observations': np.arange(8, dtype=np.float32).reshape(4, 2),
            'next_observations': np.arange(8, 16, dtype=np.float32).reshape(4, 2),
            'actions': np.arange(4, dtype=np.float32)[:, None],
            'rewards': np.arange(4, dtype=np.float32),
            'costs': np.arange(4, dtype=np.float32),
            'terminals': np.asarray([0, 1, 0, 0]),
            'timeouts': np.asarray([0, 0, 0, 1]),
        }
        adapted, _ = adapt_dataset(raw, [0.0], [3.0])
        self.assertEqual(adapted['costs'].shape, (4, 1))
        np.testing.assert_array_equal(adapted['masks'], [1, 0, 1, 1])
        np.testing.assert_array_equal(adapted['next_action_valid'], [1, 0, 1, 0])

    def test_case_b_threshold_is_explicit(self):
        threshold = discounted_uniform_budget(10.0, 200, 0.99)
        self.assertAlmostEqual(threshold, 4.3301, places=3)


if __name__ == '__main__':
    unittest.main()
