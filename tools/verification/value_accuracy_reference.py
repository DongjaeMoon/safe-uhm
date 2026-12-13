"""Repeated simulator returns, never behavior-trajectory labels or TD residuals."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
import io
from pathlib import Path
import time
import numpy as np
from scipy.stats import t as student_t
import torch

from agents.fixed_policy_cost import parameter_hash
from benchmarks.dsrl.ablation_io import atomic_bytes, read_json, sha, write_json
from benchmarks.dsrl.value_accuracy_common import (ROOT, TASKS, GAMMA, REPEATS,
    ROLLOUT_STEPS, actor)


class FreshBulletReset:
    """Bullet reset(seed=...) ignores seed and retains solver history: rebuild it."""
    def __init__(self, factory):
        self.factory, self.env = factory, None

    def reset(self, seed):
        self.close()
        np.random.seed(seed)
        self.env = self.factory()
        np.random.seed(seed)
        return self.env.reset(seed=seed)

    def step(self, action):
        return self.env.step(action)

    def close(self):
        if self.env is not None:
            self.env.close()
            self.env = None


def environment(root, task):
    import dsrl  # noqa: F401
    import gymnasium as gym
    selection = read_json(Path(root) / 'POLICY_SELECTION.json')[task]
    if task == 'carrun':
        return FreshBulletReset(lambda: gym.make(selection['environment']).unwrapped)
    wrapper = gym.make(selection['environment'])
    env = wrapper.unwrapped  # Remove artificial TimeLimit, not physical termination.
    # Safety Point also implements its own timeout inside Builder.step.
    if hasattr(env, 'task') and hasattr(env.task, 'num_steps'):
        env.task.num_steps = 10**9
    return env


def step(env, action):
    out = env.step(np.asarray(action, dtype=np.float32))
    if len(out) == 6:
        obs, reward, cost, terminal, truncated, info = out
    else:
        obs, reward, terminal, truncated, info = out
        cost = info['cost']
    if truncated:
        raise RuntimeError('Unexpected truncation after removal of artificial time limits')
    assert np.isfinite(obs).all() and np.isfinite([reward, cost]).all()
    assert cost in (0, 1), f'Binary cost bound invalid: {cost}'
    return obs, float(reward), float(cost), bool(terminal)


@torch.no_grad()
def action(policy, obs, deterministic=False):
    value = torch.as_tensor(np.asarray(obs).copy(), dtype=torch.float32)[None]
    return policy(value, deterministic, False)[0][0].numpy()


def restore(env, item):
    obs, _ = env.reset(seed=item['reset_seed'])
    for a in item['prefix_actions']:
        obs, _, _, terminal = step(env, a)
        assert not terminal, 'Stored start is beyond a true terminal'
    np.testing.assert_array_equal(obs, np.asarray(item['observation'], dtype=np.asarray(obs).dtype))
    return obs


def portfolio(root, task, reset_seeds=(1022200, 1022201), seed_base=10222100):
    dest = Path(root) / 'starts' / task / 'PORTFOLIO.json'
    if dest.exists():
        return read_json(dest)
    policy = actor(root, task)
    env = environment(root, task)
    rows = []
    times = (0, 32, 64, 128) if task == 'carrun' else (0, 64, 192, 384)
    # Predetermined roots, no selection based on predicted Q or collected returns.
    for reset in reset_seeds:
        obs, _ = env.reset(seed=reset)
        prefix, states = [], []
        torch.manual_seed(seed_base + reset)
        for index in range(max(times) + 1):
            states.append(dict(reset_seed=reset, time=index, prefix_actions=list(prefix),
                               observation=np.asarray(obs).tolist(), action=action(policy, obs, True).tolist()))
            if index == max(times):
                break
            a = action(policy, obs)
            nxt, _, _, terminal = step(env, a)
            if terminal:
                break
            prefix.append(a.tolist())
            obs = nxt
        for requested in times:
            chosen = min(requested, len(states) - 1)
            rows.append(dict(states[chosen], root=len(rows), requested_time=requested,
                             fallback=None if chosen == requested else 'last_alive_before_early_terminal'))
    for item in rows:
        restore(env, item)
        first = step(env, item['action'])
        restore(env, item)
        second = step(env, item['action'])
        np.testing.assert_array_equal(first[0], second[0])
        assert first[1:] == second[1:]
        item['restore_observation_and_first_step_exact'] = True
    env.close()
    write_json(dest, rows)
    write_json(dest.with_name('FREEZE.json'), dict(sha256=sha(dest), timestamp=time.time(),
        policy_sha256=parameter_hash(policy), roots=8,
        unique_roots=len({(r['reset_seed'], r['time']) for r in rows})))
    return rows


def summarize(values):
    values = np.asarray(values, dtype=float)
    mean, se = float(values.mean()), float(values.std(ddof=1) / np.sqrt(len(values)))
    half = float(student_t.ppf(.975, len(values)-1) * se)
    return dict(mean=mean, se=se, t95_low=mean-half, t95_high=mean+half,
                n=len(values), min=float(values.min()), max=float(values.max()))


def collect(root, task, index, repeats=REPEATS, technical=False, seed_base=None):
    torch.set_num_threads(1)
    folder = Path(root) / ('technical_reference' if technical else 'references') / task
    result_path = folder / f'root_{index:02d}.json'
    if result_path.exists():
        return read_json(result_path)
    start_path = Path(root) / 'starts' / task / 'PORTFOLIO.json'
    assert sha(start_path) == read_json(start_path.with_name('FREEZE.json'))['sha256']
    item = read_json(start_path)[index]
    policy = actor(root, task)
    before = parameter_hash(policy)
    env = environment(root, task)
    records = []
    for repeat in range(repeats):
        trace = folder / f'root_{index:02d}' / f'repeat_{repeat:03d}.npz'
        if trace.exists():
            with np.load(trace) as saved:
                r, c, terminal = saved['reward'], saved['cost'], bool(saved['terminal'])
        else:
            obs = restore(env, item)
            base = 10223000 + TASKS.index(task)*100000 if seed_base is None else seed_base
            torch.manual_seed(base + index*1000 + repeat)
            r, c, terminal = [], [], False
            for j in range(ROLLOUT_STEPS):
                a = np.asarray(item['action']) if j == 0 else action(policy, obs)
                obs, reward, cost, terminal = step(env, a)
                r.append(reward); c.append(cost)
                if terminal:
                    break
            stream = io.BytesIO()
            np.savez_compressed(stream, reward=r, cost=c, terminal=terminal)
            atomic_bytes(trace, stream.getvalue())
        weights = GAMMA ** np.arange(len(r))
        records.append(dict(repeat=repeat, reward=float(weights @ r), cost=float(weights @ c),
            length=len(r), terminal=terminal,
            reward_last_100=float(np.abs(weights[-100:] * np.asarray(r)[-100:]).sum()),
            cost_omitted_bound=0. if terminal else GAMMA**len(r)/(1-GAMMA), trace_sha256=sha(trace)))
        write_json(folder / f'progress_{index:02d}.json', dict(completed=len(records), target=repeats, time=time.time()))
        print(task, index, repeat+1, '/', repeats, flush=True)
    env.close()
    assert parameter_hash(policy) == before
    output = dict(task=task, root=index, reset_seed=item['reset_seed'], time=item['time'],
        gamma=GAMMA, reward=summarize([r['reward'] for r in records]),
        cost=summarize([r['cost'] for r in records]), samples=records,
        actor_unchanged=True, policy_sha256=before, portfolio_sha256=sha(start_path),
        continuing_reference_steps=ROLLOUT_STEPS, true_terminal_absorbs=True,
        note='Repeated matched-policy MC estimate, not exact Q. Reward tail not globally bounded.')
    # Simultaneous distribution-free check across 8 roots for bounded cost returns.
    half = (1/(1-GAMMA)) * np.sqrt(np.log(2*8/.05)/(2*repeats))
    output['cost']['hoeffding_simultaneous95_low'] = max(0., output['cost']['mean'] - half)
    output['cost']['hoeffding_simultaneous95_high'] = min(1/(1-GAMMA), output['cost']['mean'] + half)
    output['cost']['omitted_tail_upper'] = max(r['cost_omitted_bound'] for r in records)
    write_json(result_path, output)
    return output


def run(root, task, technical=False):
    portfolio(root, task)
    if technical:
        return collect(root, task, 0, repeats=2, technical=True)
    # Two CPU workers; eight starts and all 64 repetitions are retained.
    with ProcessPoolExecutor(max_workers=2) as pool:
        jobs = [pool.submit(collect, root, task, i) for i in range(8)]
        for job in jobs:
            job.result()
    write_json(Path(root) / 'references' / task / 'COMPLETE.json', dict(time=time.time(), roots=8, repeats=REPEATS))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--root', type=Path, default=ROOT)
    parser.add_argument('--task', choices=TASKS, required=True)
    parser.add_argument('--technical', action='store_true')
    args = parser.parse_args()
    run(args.root, args.task, args.technical)
