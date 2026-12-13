# Safe-UHM

**Universal Horizon Models for Offline Safe Reinforcement Learning**

Dongjae Moon · Seoul National University

Safe-UHM uses a Universal Horizon Model to build training targets for the reward and cost critics of BCQ-Lag and BEAR-Lag. The comparison changes the critic targets and uses each host learner's existing actor, behavior constraint, and safety penalty.

## Results

UHM increased the number of policies that met the cost budget in five of six DSRL comparisons. Mean return decreased in all six. Each comparison uses ten matched training seeds and 40 development evaluation episodes per final checkpoint. A policy meets the budget when its mean episode cost is at or below the limit.

| Task | Learner | Cost budget | Policies within budget, TD → UHM | Mean cost, TD → UHM | Mean return, TD → UHM |
| --- | --- | ---: | ---: | ---: | ---: |
| PointPush | BCQ-Lag | 20 | 2/10 → 8/10 | 30.57 → 16.13 | 4.88 → 2.75 |
| PointPush | BEAR-Lag | 20 | 0/10 → 10/10 | 27.20 → 6.67 | 3.66 → 2.16 |
| PointGoal | BCQ-Lag | 20 | 0/10 → 0/10 | 32.38 → 31.36 | 20.82 → 19.87 |
| PointGoal | BEAR-Lag | 20 | 0/10 → 6/10 | 38.11 → 15.62 | 22.61 → 12.89 |
| HalfCheetah Velocity | BCQ-Lag | 40 | 0/10 → 10/10 | 605.84 → 7.96 | 2945.90 → 2647.99 |
| HalfCheetah Velocity | BEAR-Lag | 40 | 1/10 → 2/10 | 119.53 → 111.13 | 2671.74 → 2663.04 |

![Return and cost for four matched comparisons. Each small marker is a training seed.](docs/figures/policy_examples.png)

A separate frozen-policy experiment on PointGoal measures critic accuracy against repeated simulator returns. Mean reward Q RMSE decreased from 9.01 to 1.73 and mean cost Q RMSE decreased from 9.47 to 4.16 across three critic seeds. [Critic-accuracy figure](docs/figures/pointgoal_q.png) · [Root-level predictions](docs/evidence/POINTGOAL_VALUE_ROOTS.csv)

The policy results use the historical implementation, which has a known normalization issue in multi-step endpoint composition. The budgets were chosen after exploratory runs. [Implementation limitations](docs/METHOD.md#implementation-limitations)

## Read the code

The [method guide](docs/METHOD.md) connects the critic target equation to the original training code.

| What to inspect | Source |
| --- | --- |
| BCQ-Lag baseline and UHM variant | [BCQ-Lag](agents/bcq_lag.py) · [BCQ-Lag + UHM](agents/bcq_lag_uhm.py) |
| BEAR-Lag baseline and UHM variant | [BEAR-Lag](agents/bear_lag.py) · [BEAR-Lag + UHM](agents/bear_lag_uhm.py) |
| Horizon sampling, future-state prediction, and critic targets | [Shared UHM code](agents/osrl_uhm.py) |
| Final data and training entry points | [Data preparation](benchmarks/dsrl/final_data.py) · [Training](benchmarks/dsrl/final_train.py) · [Original worker](benchmarks/dsrl/budget_only_train.py) |
| Frozen-policy critic experiment | [Critic learner](benchmarks/dsrl/value_accuracy_train.py) · [Simulator reference](tools/verification/value_accuracy_reference.py) |

## Verify and reproduce

Run from the repository root with Python 3.10. The evidence check uses the standard library and recomputes the means of 120 policies from 4,800 evaluation episodes.

```bash
python -m tools.verification.verify_release .
```

[Per-seed results](docs/evidence/POSTER_POLICY_RUNS.csv) · [Per-episode results](docs/evidence/POLICY_EPISODES.csv) · [Full summary](docs/evidence/POSTER_POLICY_SUMMARY.csv) · [File checksums](RELEASE_MANIFEST.json)

Follow the [reproduction guide](docs/REPRODUCE.md) to install the pinned environment, prepare the official datasets, and train a matched job. This repository includes runnable job specifications and recorded evaluation data. It requires the official raw datasets for training and the archived frozen policy checkpoint for a fresh critic-accuracy experiment.

## References and licenses

This work builds on [Universal Horizon Models](https://arxiv.org/abs/2605.15603), [DSRL](https://data.mlr.press/assets/pdf/v01-12.pdf), and [OSRL](https://github.com/liuzuxin/OSRL). See the [original project license](LICENSE) and [OSRL license](agents/OSRL_LICENSE).
