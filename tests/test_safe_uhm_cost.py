"""Tests for the UHM-native safety-cost path."""

import unittest

import jax.numpy as jnp
import numpy as np

from agents.safe_uhm import SafeUHMAgent, cost_uhm_target, get_config


class SafeUHMCostTest(unittest.TestCase):
    def test_snapshot_target_parity_scalar_and_multicost(self):
        # Fixed fixture evaluated from the 2026-09-05 experiment expression:
        # c + m * (A * c_hat + B * max_e Q_C,e).
        immediate = jnp.asarray([[1.0], [2.0]])
        masks = jnp.asarray([0.0, 1.0])
        result = cost_uhm_target(
            immediate, masks, jnp.asarray([3.0, 3.0]),
            jnp.asarray([[10.0], [10.0]]), jnp.asarray([4.0, 4.0]),
            jnp.asarray([[20.0], [20.0]]))
        np.testing.assert_allclose(result, [[1.0], [112.0]])
        multi = cost_uhm_target(
            jnp.ones((2, 3)), masks, jnp.ones(2),
            jnp.full((2, 3), 2.0), jnp.full(2, 3.0),
            jnp.full((2, 3), 4.0))
        self.assertEqual(multi.shape, (2, 3))
        np.testing.assert_allclose(multi[0], jnp.ones(3))

    def test_network_shapes(self):
        rng = np.random.RandomState(3)
        data = {
            'observations': rng.normal(size=(12, 4)).astype(np.float32),
            'next_observations': rng.normal(size=(12, 4)).astype(np.float32),
            'rewards': rng.normal(size=12).astype(np.float32),
            'costs': np.abs(rng.normal(size=(12, 1))).astype(np.float32),
        }
        actions = rng.normal(size=(12, 2)).astype(np.float32)
        config = get_config()
        config.actor_hidden_dims = (8,)
        config.value_hidden_dims = (8,)
        config.reward_hidden_dims = (8,)
        config.cost_hidden_dims = (8,)
        config.encoder = None
        agent = SafeUHMAgent.create(
            0, jnp.asarray(data['observations'][:1]),
            jnp.asarray(actions[:1]), config, data)
        self.assertEqual(agent.network.select('cost_model')(
            jnp.asarray(data['observations'][:3]),
            jnp.asarray(actions[:3])).shape, (3, 1))
        self.assertEqual(agent.network.select('cost_critic')(
            jnp.asarray(data['observations'][:3]),
            jnp.asarray(actions[:3])).shape, (2, 3, 1))


if __name__ == '__main__':
    unittest.main()
