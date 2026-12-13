"""Prepare the three final-cohort datasets with the original density=1 loader."""
import argparse
import json
from pathlib import Path

from benchmarks.dsrl import task_expansion_data as original

TASKS = {'pointpush': 'OfflinePointPush1Gymnasium-v0',
         'pointgoal': 'OfflinePointGoal1Gymnasium-v0',
         'halfcheetah_velocity': 'OfflineHalfCheetahVelocityGymnasium-v1'}
RAW_SHA256 = {
    'pointpush': 'e430e19fc68df509750a0d0ef0da043a158850d70fbc8d69346080ce14f166dd',
    'pointgoal': 'ec6f9d7c48b9e789c484a5aa15b060f4212e05f479f96548bb155f385aa1ee66',
    'halfcheetah_velocity': 'cdafacd97449bc7397aedbb829c11582512cb998d0077bc6e341c7951f7ab98f',
}


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', required=True, type=Path)
    args = parser.parse_args()
    original.TASKS = TASKS
    original.prepare(args.root.resolve())
    for task, checksum in RAW_SHA256.items():
        manifest = json.loads((args.root / 'data' / task / 'manifest.json').read_text())
        assert manifest['raw_sha256'] == checksum, f'{task}: dataset differs from the final cohort'
