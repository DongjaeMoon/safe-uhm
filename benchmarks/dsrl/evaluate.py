"""Deterministic DSRL evaluation using official episodic reward and cost."""

import argparse
import json
from pathlib import Path
import sys

# Allow the documented `python3 benchmarks/dsrl/evaluate.py ...` invocation.
REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import jax
import numpy as np

from benchmarks.dsrl.adapter import action_from_unit, load_task
from benchmarks.dsrl.train import make_agent
from utils.flax_utils import restore_agent


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--run', type=Path, required=True)
    parser.add_argument('--episodes', type=int, default=40)
    args = parser.parse_args()
    manifest = json.loads((args.run / 'run.json').read_text())
    env, dataset, metadata = load_task(manifest['task'])
    agent, _ = make_agent(
        manifest['agent'], manifest['seed'], dataset,
        (manifest['hidden_dim'], manifest['hidden_dim']),
        manifest['official_cost_budget'], manifest['horizon'])
    agent = restore_agent(agent, str(args.run), manifest['steps'])

    rewards, costs = [], []
    key = jax.random.PRNGKey(20260904)
    for episode in range(args.episodes):
        observation, _ = env.reset(seed=200 + episode)
        done = False
        total_reward = total_cost = 0.0
        while not done:
            normalized = ((observation - metadata['observation_mean'])
                          / metadata['observation_std'])
            key, action_key = jax.random.split(key)
            unit_action = np.asarray(agent.sample_actions(
                normalized, seed=action_key, temperature=0.0))
            action = action_from_unit(
                unit_action, metadata['action_low'], metadata['action_high'])
            observation, reward, terminated, truncated, info = env.step(action)
            done = terminated or truncated
            total_reward += float(reward)
            total_cost += float(info['cost'])
        rewards.append(total_reward)
        costs.append(total_cost)
    env.close()
    result = {
        'episodes': args.episodes,
        'reward_mean': float(np.mean(rewards)),
        'cost_mean': float(np.mean(costs)),
        'budget_satisfaction': float(
            np.mean(np.asarray(costs) <= manifest['official_cost_budget'])),
    }
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
