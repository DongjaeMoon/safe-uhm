# Safe-UHM review repository

Safe-UHM extends the published reward-only Universal Horizon Model with an
action-conditional cost model, twin cost critic, UHM-native cost target, and
an adaptive constrained actor. This repository starts at upstream UHM commit
`8d22b5876ebd4b554f8e30c60630b51f45559b4f`.

Install the review environment and an editable checkout of DSRL:

```bash
python -m pip install -r requirements-repro.txt
python -m pip install -e /path/to/DSRL
```

Run unit tests and a short benchmark smoke:

```bash
JAX_PLATFORMS=cpu python -m unittest discover -s tests -v
DSRL_DATASET_DIR=/path/to/dsrl-data python -m benchmarks.dsrl.train \
  --task OfflineCarRun-v0 --agent safe_uhm --steps 10 --hidden-dim 8 \
  --output /tmp/safe-uhm-smoke
```

The corresponding 100k-update development protocol uses `--steps 100000
--hidden-dim 256`; it is documented for reproduction and is not run as part of
review. The main review path is [original UHM](agents/uhm.py) →
[Safe-UHM](agents/safe_uhm.py) → [equations](SAFE_UHM_MATH.md) →
[file-level diff](DIFF_FROM_UHM.md). DSRL-specific semantics live under
`benchmarks/dsrl/`, outside the agent.
