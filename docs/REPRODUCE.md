# Reproducing the final Safe-UHM cohort

The policy benchmark uses PointPush, PointGoal and HalfCheetah Velocity with BCQ-Lag and BEAR-Lag. Each learner uses ten matched seeds per target type. The archived evaluations cover 40 fixed development resets per final checkpoint.

## Verify the recorded results

From a fresh clone or extracted archive, run the following command with Python 3.10. This uses the standard library.

```bash
python -m tools.verification.verify_release .
```

The verifier checks the published file checksums and recomputes each policy's return and cost from the 4,800 episode records. [Policy summaries](evidence/POSTER_POLICY_SUMMARY.csv) · [Episode records](evidence/POLICY_EPISODES.csv)

The [recorded configurations](evidence/configs/) use relative archive locators for machine-specific paths. The per-seed table retains the original config and completion-record hashes. Use [job specifications](evidence/jobs/) for training.

## Set up the training environment

Use Python 3.10 and [the pinned requirements](../requirements-final.txt). The recorded runtime used Torch 1.13.1, NumPy 1.26.4 and MuJoCo 2.3.0. A fresh install on another system has yet to be verified.

OSRL's installed package omits the experiment configurations. Keep a source checkout of the pinned OSRL revision on `PYTHONPATH` to provide them.

```bash
python3.10 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-final.txt

git clone https://github.com/liuzuxin/OSRL.git ../osrl-safeuhm
git -C ../osrl-safeuhm checkout --detach 03a4586463690566ec8d7830ca4027b46d4ad02f
export PYTHONPATH="$PWD:$PWD/../osrl-safeuhm"
```

The research runs used W&B online. To use the recorded logging setup, authenticate W&B in a separate Python environment with `wandb==0.28.1` and set `SAFEUHM_WANDB_PYTHON` to that interpreter. The runner also accepts `--wandb-mode offline` and writes local JSONL metrics.

## Prepare the data and train one policy

Run long jobs inside tmux. The data command reuses the historical preprocessing at density 1 and verifies the three raw dataset checksums. The datasets contain 2,379,000 PointPush transitions, 2,022,000 PointGoal transitions and 2,495,000 HalfCheetah Velocity transitions. [Dataset entry point](../benchmarks/dsrl/final_data.py)

```bash
python -m benchmarks.dsrl.final_data --root outputs/reproduction

mkdir -p outputs/reproduction/jobs
cp docs/evidence/jobs/*.json outputs/reproduction/jobs/
export DSRL_DATASET_DIR="$PWD/outputs/reproduction/raw"

python -m benchmarks.dsrl.final_train \
  --root outputs/reproduction --job pointpush_bcq_uhm_b20_s0_100k \
  --gpu 0 --wandb-mode online
```

The example trains the seed-0 PointPush BCQ-Lag + UHM policy. Pass the job ID from `docs/evidence/jobs/` to select another policy. Choose an available physical GPU. The full budget is 100,000 updates for BCQ-Lag and 300,000 for BEAR-Lag. For a new attempt after a partial run, use a fresh run directory so final records and checkpoint provenance stay aligned.

## Inspect critic accuracy

The separate frozen-policy experiment compares learned Q values with Monte Carlo estimates on eight PointGoal state-action pairs. The [root CSV](evidence/POINTGOAL_VALUE_ROOTS.csv) contains the predictions and references used to compute the reported RMSE. A fresh simulator comparison requires the frozen policy checkpoint, policy selection record and reference manifests from the research archive. [Critic training worker](../benchmarks/dsrl/value_accuracy_train.py) · [Simulator reference collector](../tools/verification/value_accuracy_reference.py)

The policy benchmark preserves the historical endpoint normalization issue. See the [method guide](METHOD.md#implementation-limitations) for its scope and the interpretation of the development results.
