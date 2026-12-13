"""Portable raw-data location around the unchanged historical training worker."""
import os
from pathlib import Path

from benchmarks.dsrl import ablation_train, budget_only_train

original_environment = ablation_train.environment


def environment(*args, **kwargs):
    data = Path(os.environ.get('DSRL_DATASET_DIR', 'outputs/dsrl_raw')).resolve()
    original_environment(*args, **kwargs)
    os.environ['DSRL_DATASET_DIR'] = str(data)


if __name__ == '__main__':
    ablation_train.environment = environment
    budget_only_train.main()
