"""Materialize the exact DSRL default preprocessing once; immutable mmap cache."""
import argparse
import os
from pathlib import Path

import numpy as np

from benchmarks.dsrl.ablation_io import read_json, sha, write_json, write_csv
from benchmarks.dsrl.overnight_spec import TASKS

EXPECTED = {
    'pointpush': (2379000, 'e430e19fc68df509750a0d0ef0da043a158850d70fbc8d69346080ce14f166dd'),
    'pointgoal': (2022000, 'ec6f9d7c48b9e789c484a5aa15b060f4212e05f479f96548bb155f385aa1ee66'),
}
FIELDS = ('observations', 'next_observations', 'actions', 'rewards', 'costs', 'terminals', 'timeouts')


def load(root, task):
    folder = Path(root).resolve() / 'data' / task
    meta = read_json(folder / 'manifest.json')
    arrays = {key: np.load(folder / (key + '.npy'), mmap_mode='r') for key in (*FIELDS, 'next_actions', 'masks')}
    with np.load(folder / 'statistics.npz') as f:
        stats = {key: f[key] for key in f.files}
    return arrays, stats, meta


def prepare(root):
    os.environ['CUDA_VISIBLE_DEVICES'] = ''
    os.environ['MPLBACKEND'] = 'Agg'
    os.environ['DSRL_DATASET_DIR'] = '/home/intern_dongjae/datasets/dsrl'
    import dsrl  # noqa
    import gymnasium as gym
    import matplotlib.pyplot as plt
    root = Path(root).resolve()
    for task, env_id in TASKS.items():
        folder = root / 'data' / task
        folder.mkdir(parents=True, exist_ok=True)
        if (folder / 'manifest.json').exists():
            meta = read_json(folder / 'manifest.json')
            for name, digest in meta['files'].items():
                assert sha(folder / name) == digest, name
            continue
        env = gym.make(env_id)
        try:
            env.unwrapped.set_target_cost(10)
            raw_path = Path(env.unwrapped.dataset_filepath)
            assert raw_path.is_file(), raw_path
            assert sha(raw_path) == EXPECTED[task][1]
            raw = env.unwrapped.get_dataset()
            cwd = Path.cwd()
            try:
                os.chdir(folder)  # DSRL emits its own descriptive scatter here.
                data = env.unwrapped.pre_process_data(raw, density=1.)
            finally:
                os.chdir(cwd)
                plt.close('all')
            assert len(data['rewards']) == EXPECTED[task][0]
            for key in FIELDS:
                np.testing.assert_array_equal(raw[key], data[key])
                assert np.isfinite(data[key]).all(), key
                np.save(folder / (key + '.npy'), data[key], allow_pickle=False)
            assert np.isin(data['costs'], [0, 1]).all()
            assert np.all(np.abs(data['actions']) <= 1 + 1e-6)
            end = np.flatnonzero(np.logical_or(data['terminals'], data['timeouts']))
            lengths = np.diff(np.r_[-1, end])
            assert end[-1] == len(data['rewards']) - 1
            assert (lengths == 1000).all()
            nxt_actions = np.roll(data['actions'], -1, axis=0)
            nxt_actions[end] = 0.
            np.save(folder / 'next_actions.npy', nxt_actions, allow_pickle=False)
            np.save(folder / 'masks.npy', 1 - data['terminals'].astype(np.float32), allow_pickle=False)
            delta = data['next_observations'] - data['observations']
            std = delta.std(0)
            stats = dict(delta_observation_mean=delta.mean(0),
                delta_observation_std=np.maximum(std, np.float32(1e-6)),
                observation_min=data['observations'].min(0), observation_max=data['observations'].max(0),
                reward_min=data['rewards'].min(0), reward_max=data['rewards'].max(0),
                cost_min=np.array([data['costs'].min()], np.float32),
                cost_max=np.array([data['costs'].max()], np.float32))
            np.savez(folder / 'statistics.npz', **stats)
            episodes = [dict(episode=i, reward=float(data['rewards'][e-999:e+1].sum()),
                             cost=float(data['costs'][e-999:e+1].sum())) for i, e in enumerate(end)]
            write_csv(folder / 'episodes.csv', episodes)
            write_json(folder / 'manifest.json', dict(task=env_id, raw_path=str(raw_path),
                raw_sha256=EXPECTED[task][1], rows=len(data['rewards']), episodes=len(end), horizon=1000,
                observation_dim=data['observations'].shape[1], action_dim=data['actions'].shape[1],
                terminal_count=int(data['terminals'].sum()), timeout_count=int(data['timeouts'].sum()),
                budget=10, data_protocol='dsrl-full-raw-density1', observation_normalization='none',
                official_preprocessing_identity_verified=True, delta_std_floor=1e-6,
                files={p.name: sha(p) for p in sorted(folder.glob('*.np*'))}))
            del raw, data, delta
        finally:
            env.close()
        print('DATA VERIFIED', task, flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--root', required=True)
    prepare(parser.parse_args().root)
