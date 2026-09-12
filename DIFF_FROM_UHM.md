# Difference from original UHM

Baseline: `8d22b5876ebd4b554f8e30c60630b51f45559b4f` from
`https://github.com/rllab-snu/UHM.git`.

## Changed and added files

- `utils/networks.py`: honor `value_dim` and optionally preserve a scalar
  channel axis; the default scalar reward API is unchanged.
- `agents/__init__.py`: register the single review implementation as
  `safe_uhm`.
- `agents/safe_uhm.py`: add the cost model, twin-max cost critic, UHM-native
  cost target, normalized constraint, softplus multiplier, and dual update.
- `benchmarks/dsrl/adapter.py`: normalize observations/actions and construct
  channel-preserving costs, successor actions, and masks.
- `benchmarks/dsrl/cost_semantics.py`: isolate terminal/timeout and CASE-B
  budget mapping.
- `benchmarks/dsrl/train.py`, `evaluate.py`: minimal offline training and
  official episodic evaluation entry points.
- `tests/`: shape, parity, target, constraint, dual, and adapter checks.
- `README.md`, `RUNNING.md`, `SAFE_UHM_MATH.md`, `MIGRATION_NOTES.md`:
  human review and reproduction documentation.

## New equations

The new target is
`c + m(A c_hat + B max_e Q_C,e^-)`. The actor adds
`sum_i softplus(z_i) ReLU(Q_C,i-d_i)/max(d_i,epsilon)`, and the dual minimizes
the negative multiplier-weighted signed normalized violation. Full notation
is in `SAFE_UHM_MATH.md`.

## Intentionally unchanged

- UHM future-state flow, sampled horizon, masks, and resolvent coefficients.
- Scalar reward model and twin-min reward target.
- Reward normalization, behavior-cloning term, target updates, and action
  distribution.
- Existing UHM agent and its default scalar value shapes.
- Root `main.py` is byte-identical to the baseline; DSRL integration is
  isolated under `benchmarks/dsrl/`.

## Known limitations

- The internal discounted threshold is not the official undiscounted DSRL
  budget; it is an explicit CASE-B mapping.
- Cost calibration is task-dependent. CarRun is the current positive anchor;
  PointPush and PointGoal reduce cost but do not retain reward.
- The held-out final test partition has not been opened.
- Historical diagnostic branches (TD, MC auxiliary, qoff/qcoef/stable) are
  excluded. Their source snapshots and checkpoints remain migration evidence.
- Old snapshot checkpoints are not promised to deserialize into this cleaned
  class because the dual-state field name and removed diagnostic configuration
  differ. Mathematical parity is tested; checkpoint conversion is not hidden.
- The clean agent is reviewed and tested for vector observations. Visual
  encoder behavior has not been validated for the safety extension.
