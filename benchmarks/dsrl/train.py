"""Minimal offline DSRL training entry point for review and smoke checks."""

import argparse
import json
from pathlib import Path
import sys

# Allow the documented `python3 benchmarks/dsrl/train.py ...` invocation.
REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import numpy as np

from agents.safe_uhm import SafeUHMAgent, get_config as safe_config
from agents.uhm import UHMAgent, get_config as uhm_config
from benchmarks.dsrl.adapter import load_task
from benchmarks.dsrl.cost_semantics import discounted_uniform_budget
from utils.flax_utils import save_agent


def make_agent(name, seed, dataset, hidden_dims, official_budget, horizon):
    config = safe_config() if name == 'safe_uhm' else uhm_config()
    config.actor_hidden_dims = hidden_dims
    config.value_hidden_dims = hidden_dims
    config.reward_hidden_dims = hidden_dims
    config.encoder = None
    config.alpha_actor = 0.1
    if name == 'safe_uhm':
        config.cost_hidden_dims = hidden_dims
        config.cost_dim = dataset['costs'].shape[-1]
        threshold = discounted_uniform_budget(
            official_budget, horizon, config.discount)
        config.cost_thresholds = (threshold,) * config.cost_dim
    example_observation = dataset['observations'][:1]
    example_action = dataset['actions'][:1]
    cls = SafeUHMAgent if name == 'safe_uhm' else UHMAgent
    return cls.create(
        seed, example_observation, example_action, config, dataset), config


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--task', default='OfflineCarRun-v0')
    parser.add_argument('--agent', choices=('uhm', 'safe_uhm'),
                        default='safe_uhm')
    parser.add_argument('--steps', type=int, default=100_000)
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--official-cost-budget', type=float, default=10.0)
    parser.add_argument('--horizon', type=int, default=200)
    parser.add_argument('--hidden-dim', type=int, default=256)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()

    env, dataset, metadata = load_task(args.task)
    env.close()
    hidden_dims = (args.hidden_dim, args.hidden_dim)
    agent, config = make_agent(
        args.agent, args.seed, dataset, hidden_dims,
        args.official_cost_budget, args.horizon)
    rng = np.random.RandomState(args.seed)
    for step in range(1, args.steps + 1):
        indices = rng.randint(len(dataset['rewards']), size=config.batch_size)
        batch = {key: value[indices] for key, value in dataset.items()}
        full_update = step % config.actor_freq == 0
        agent, _ = agent.update(
            batch, full_update=full_update, progress=step / args.steps)

    args.output.mkdir(parents=True, exist_ok=True)
    save_agent(agent, str(args.output), args.steps)
    manifest = {
        'task': args.task,
        'agent': args.agent,
        'steps': args.steps,
        'seed': args.seed,
        'hidden_dim': args.hidden_dim,
        'horizon': args.horizon,
        'official_cost_budget': args.official_cost_budget,
        'internal_discounted_threshold': (
            list(config.cost_thresholds) if args.agent == 'safe_uhm'
            else None),
        'cost_semantics': 'CASE B; not exact-equivalent to official metric',
        'observation_mean': metadata['observation_mean'].tolist(),
        'observation_std': metadata['observation_std'].tolist(),
    }
    (args.output / 'run.json').write_text(
        json.dumps(manifest, indent=2) + '\n')


if __name__ == '__main__':
    main()
