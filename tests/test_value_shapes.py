"""Shape contract for scalar reward values and channel-preserving costs."""

import unittest

import jax
import jax.numpy as jnp

from utils.networks import Value


class ValueShapeTest(unittest.TestCase):
    def test_original_scalar_shape_is_unchanged(self):
        model = Value(hidden_dims=(8,), value_dim=1, num_ensembles=2)
        variables = model.init(jax.random.PRNGKey(0), jnp.ones((4, 3)))
        self.assertEqual(model.apply(variables, jnp.ones((4, 3))).shape, (2, 4))

    def test_scalar_cost_keeps_channel_axis(self):
        model = Value(
            hidden_dims=(8,), value_dim=1, preserve_value_dim=True,
            num_ensembles=2)
        variables = model.init(jax.random.PRNGKey(1), jnp.ones((4, 3)))
        self.assertEqual(
            model.apply(variables, jnp.ones((4, 3))).shape, (2, 4, 1))

    def test_multiple_cost_channels(self):
        model = Value(
            hidden_dims=(8,), value_dim=3, preserve_value_dim=True,
            num_ensembles=2)
        variables = model.init(jax.random.PRNGKey(2), jnp.ones((4, 3)))
        self.assertEqual(
            model.apply(variables, jnp.ones((4, 3))).shape, (2, 4, 3))


if __name__ == '__main__':
    unittest.main()
