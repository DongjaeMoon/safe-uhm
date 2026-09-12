"""Explicit DSRL termination and cost-budget semantics."""

import numpy as np


def continuation_mask(terminals, timeouts):
    """Return 1 for transitions that may bootstrap.

    DSRL true terminals stop bootstrap. Time-limit truncations retain it.
    The stored next observation must therefore be the pre-reset successor.
    """
    terminals = np.asarray(terminals, dtype=bool).reshape(-1)
    timeouts = np.asarray(timeouts, dtype=bool).reshape(-1)
    if terminals.shape != timeouts.shape:
        raise ValueError('terminals and timeouts must have the same shape')
    if np.any(terminals & timeouts):
        raise ValueError('a transition cannot be terminal and timeout')
    return (1.0 - terminals.astype(np.float32))


def discounted_uniform_budget(episodic_budget, horizon, discount):
    """CASE-B diagnostic threshold for a uniform per-step cost budget.

    This maps an undiscounted episodic budget to a discounted finite-horizon
    critic threshold. It is not an exact equivalence for arbitrary policies.
    """
    if horizon <= 0 or not 0 < discount < 1:
        raise ValueError('horizon must be positive and discount must be in (0, 1)')
    per_step_budget = float(episodic_budget) / int(horizon)
    return per_step_budget * (1.0 - discount ** horizon) / (1.0 - discount)
