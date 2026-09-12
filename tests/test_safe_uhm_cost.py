"""Tests for the UHM-native safety-cost path."""

import unittest

import jax.numpy as jnp
import numpy as np

from agents.safe_uhm import (
    SafeUHMAgent,
    cost_uhm_target,
    dual_loss,
    get_config,
    lagrange_multipliers,
    normalized_constraint,
)
from agents.uhm import UHMAgent, get_config as get_uhm_config


class SafeUHMCostTest(unittest.TestCase):
    @staticmethod
    def dataset(cost_dim=1):
        rng = np.random.RandomState(3)
        observations = rng.normal(size=(12, 4)).astype(np.float32)
        actions = rng.normal(size=(12, 2)).astype(np.float32)
        return {
            'observations': observations,
            'next_observations': rng.normal(size=(12, 4)).astype(np.float32),
            'actions': actions,
            'next_actions': np.roll(actions, -1, axis=0),
            'rewards': rng.normal(size=12).astype(np.float32),
            'costs': np.abs(
                rng.normal(size=(12, cost_dim))).astype(np.float32),
            'masks': np.ones(12, dtype=np.float32),
        }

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
        data = self.dataset()
        actions = data['actions']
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

    def test_reward_path_initialization_matches_original_uhm(self):
        data = self.dataset()
        original_config = get_uhm_config()
        safe_config = get_config()
        for config in (original_config, safe_config):
            config.actor_hidden_dims = (8,)
            config.value_hidden_dims = (8,)
            config.reward_hidden_dims = (8,)
            config.encoder = None
        safe_config.cost_hidden_dims = (8,)
        original = UHMAgent.create(
            9, jnp.asarray(data['observations'][:1]),
            jnp.asarray(data['actions'][:1]), original_config, data)
        safe = SafeUHMAgent.create(
            9, jnp.asarray(data['observations'][:1]),
            jnp.asarray(data['actions'][:1]), safe_config, data)
        for name in ('actor', 'critic', 'critic_vf', 'reward'):
            left = original.network.params['modules_' + name]
            right = safe.network.params['modules_' + name]
            for left_leaf, right_leaf in zip(
                    __import__('jax').tree_util.tree_leaves(left),
                    __import__('jax').tree_util.tree_leaves(right)):
                np.testing.assert_array_equal(left_leaf, right_leaf)

    def test_actor_constraint_and_dual_direction(self):
        cost_q = jnp.asarray([[20.0, 5.0]])
        constraint = normalized_constraint(cost_q, (10.0, 10.0))
        np.testing.assert_allclose(constraint, [[1.0, 0.0]])
        parameters = jnp.zeros(2)
        self.assertTrue(np.all(np.asarray(lagrange_multipliers(parameters)) >= 0))
        gradients = __import__('jax').grad(dual_loss)(
            parameters, jnp.asarray([1.0, -1.0]))
        self.assertLess(float(gradients[0]), 0.0)
        self.assertGreater(float(gradients[1]), 0.0)


if __name__ == '__main__':
    unittest.main()
