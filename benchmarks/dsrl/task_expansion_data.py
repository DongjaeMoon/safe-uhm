"""Download official DSRL files; verify density=1 identity, cache whole episodes."""
import os
from pathlib import Path
import subprocess

import numpy as np

from benchmarks.dsrl.ablation_io import read_json, sha, write_csv, write_json
from benchmarks.dsrl.overnight_data import FIELDS
from benchmarks.dsrl.task_expansion_spec import ROOT, TASKS


def episode_bounds(data):
    ends = np.flatnonzero(np.logical_or(data['terminals'], data['timeouts']))
    assert len(ends) and ends[-1] == len(data['rewards']) - 1, 'Incomplete trailing episode'
    starts = np.r_[0, ends[:-1] + 1]
    lengths = ends - starts + 1
    assert np.all((lengths > 0) & (lengths <= 1000))
    return starts, ends, lengths


def prepare(root=ROOT):
    root = Path(root)
    raw_dir = root / 'raw'
    raw_dir.mkdir(parents=True, exist_ok=True)
    os.environ.update(CUDA_VISIBLE_DEVICES='', MPLBACKEND='Agg', DSRL_DATASET_DIR=str(raw_dir))
    import dsrl  # noqa: F401
    import gymnasium as gym
    import matplotlib.pyplot as plt
    for task, env_id in TASKS.items():
        folder = root / 'data' / task
        folder.mkdir(parents=True, exist_ok=True)
        if (folder / 'manifest.json').exists():
            meta = read_json(folder / 'manifest.json')
            assert sha(meta['raw_path']) == meta['raw_sha256']
            for name, digest in meta['files'].items():
                assert sha(folder / name) == digest, name
            continue
        env = gym.make(env_id)
        try:
            obs, _ = env.reset(seed=1020000)
            assert np.isfinite(obs).all() and env.spec.max_episode_steps == 1000
            assert (env.action_space.low == -1).all() and (env.action_space.high == 1).all()
            url = env.unwrapped.dataset_url
            cached = Path('/home/intern_dongjae/datasets/dsrl') / url.rsplit('/', 1)[-1]
            raw_path = cached if cached.exists() else raw_dir / cached.name
            if not raw_path.exists():
                partial = raw_path.with_suffix('.hdf5.part')
                subprocess.run(['curl', '--fail', '--location', '--retry', '3',
                                '--connect-timeout', '30', '--max-time', '1800',
                                '--output', str(partial), url], check=True)
                # A failed/partial transfer is never mistaken for a complete dataset.
                import h5py
                with h5py.File(partial) as h5:
                    assert all(k in h5 for k in FIELDS)
                partial.rename(raw_path)
            raw = env.unwrapped.get_dataset(h5path=str(raw_path))
            env.unwrapped.set_target_cost(20)  # Only the descriptive DSRL plot/score.
            previous = Path.cwd()
            try:
                os.chdir(folder)
                data = env.unwrapped.pre_process_data(raw, density=1.)
            finally:
                os.chdir(previous)
                plt.close('all')
            for key in FIELDS:
                np.testing.assert_array_equal(data[key], raw[key])
                assert np.isfinite(data[key]).all(), key
                np.save(folder / (key + '.npy'), data[key], allow_pickle=False)
            assert np.isin(data['costs'], [0, 1]).all()
            assert np.all(np.abs(data['actions']) <= 1 + 1e-6)
            starts, ends, lengths = episode_bounds(data)
            actions = np.roll(data['actions'], -1, axis=0)
            actions[ends] = 0
            np.save(folder / 'next_actions.npy', actions, allow_pickle=False)
            np.save(folder / 'masks.npy', 1-data['terminals'].astype(np.float32), allow_pickle=False)
            delta = data['next_observations'] - data['observations']
            stats = dict(delta_observation_mean=delta.mean(0),
                         delta_observation_std=np.maximum(delta.std(0), np.float32(1e-6)),
                         observation_min=data['observations'].min(0),
                         observation_max=data['observations'].max(0),
                         reward_min=data['rewards'].min(), reward_max=data['rewards'].max(),
                         cost_min=np.array([0.], np.float32), cost_max=np.array([1.], np.float32))
            np.savez(folder / 'statistics.npz', **stats)
            write_csv(folder / 'episodes.csv', [
                dict(episode=i, start=int(a), end=int(b), length=int(b-a+1),
                     reward=float(data['rewards'][a:b+1].sum()),
                     cost=float(data['costs'][a:b+1].sum()))
                for i, (a, b) in enumerate(zip(starts, ends))])
            write_json(folder / 'manifest.json', dict(
                task=env_id, raw_path=str(raw_path), dataset_url=url, raw_sha256=sha(raw_path),
                rows=len(data['rewards']), episodes=len(ends), horizon=1000,
                observation_dim=len(obs), action_dim=env.action_space.shape[0],
                terminal_count=int(data['terminals'].sum()), timeout_count=int(data['timeouts'].sum()),
                episode_length_min=int(lengths.min()), episode_length_max=int(lengths.max()),
                episode_length_mean=float(lengths.mean()), immediate_cost_density=float(data['costs'].mean()),
                data_protocol='dsrl-full-raw-density1', observation_normalization='none',
                official_preprocessing_identity_verified=True, delta_std_floor=1e-6,
                known_legacy_delta_mean_max=float(np.abs(stats['delta_observation_mean']).max()),
                files={p.name: sha(p) for p in sorted(folder.glob('*.np*'))}))
            print('DATA VERIFIED', task, len(data['rewards']), len(ends), flush=True)
            del raw, data, delta, actions
        finally:
            env.close()


if __name__ == '__main__':
    prepare()
