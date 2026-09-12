"""Small DSRL-to-UHM dataset adapter with auditable action/mask contracts."""

import numpy as np

from benchmarks.dsrl.cost_semantics import continuation_mask


def action_to_unit(actions, low, high):
    low = np.asarray(low, dtype=np.float32)
    high = np.asarray(high, dtype=np.float32)
    return np.clip(2.0 * (np.asarray(actions) - low) / (high - low) - 1.0,
                   -1.0, 1.0).astype(np.float32)


def action_from_unit(actions, low, high):
    low = np.asarray(low, dtype=np.float32)
    high = np.asarray(high, dtype=np.float32)
    return (low + 0.5 * (np.asarray(actions) + 1.0) * (high - low)).astype(
        np.float32)


def observation_statistics(observations):
    observations = np.asarray(observations, dtype=np.float32)
    return observations.mean(axis=0), np.maximum(
        observations.std(axis=0), 1e-6)


def adapt_dataset(raw, action_low, action_high, observation_mean=None,
                  observation_std=None):
    """Convert a DSRL mapping into the fields consumed by UHM/Safe-UHM."""
    observations = np.asarray(raw['observations'], dtype=np.float32)
    next_observations = np.asarray(raw['next_observations'], dtype=np.float32)
    if observation_mean is None or observation_std is None:
        observation_mean, observation_std = observation_statistics(observations)
    observations = (observations - observation_mean) / observation_std
    next_observations = (next_observations - observation_mean) / observation_std

    terminals = np.asarray(raw['terminals'], dtype=np.float32).reshape(-1)
    timeouts = np.asarray(raw['timeouts'], dtype=np.float32).reshape(-1)
    episode_ends = (terminals > 0.5) | (timeouts > 0.5)
    actions = action_to_unit(raw['actions'], action_low, action_high)
    next_actions = np.roll(actions, -1, axis=0)
    next_actions[episode_ends] = 0.0
    next_action_valid = (~episode_ends).astype(np.float32)

    costs = np.asarray(raw['costs'], dtype=np.float32)
    if costs.ndim == 1:
        costs = costs[:, None]
    return {
        'observations': observations.astype(np.float32),
        'next_observations': next_observations.astype(np.float32),
        'actions': actions,
        'next_actions': next_actions,
        'next_action_valid': next_action_valid,
        'rewards': np.asarray(raw['rewards'], dtype=np.float32).reshape(-1),
        'costs': costs,
        'terminals': terminals,
        'timeouts': timeouts,
        'masks': continuation_mask(terminals, timeouts),
    }, {
        'observation_mean': np.asarray(observation_mean, dtype=np.float32),
        'observation_std': np.asarray(observation_std, dtype=np.float32),
        'action_low': np.asarray(action_low, dtype=np.float32),
        'action_high': np.asarray(action_high, dtype=np.float32),
    }


def load_task(task):
    """Load an installed DSRL task without downloading or modifying data."""
    import dsrl  # noqa: F401 -- import registers DSRL environments.
    import gymnasium as gym

    env = gym.make(task)
    raw = env.get_dataset()
    dataset, metadata = adapt_dataset(
        raw, env.action_space.low, env.action_space.high)
    return env, dataset, metadata
