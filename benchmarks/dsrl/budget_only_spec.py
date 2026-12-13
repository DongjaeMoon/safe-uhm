"""One experimental variable: episodic cost budget. No actor/target tuning."""
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
ROOT = REPO / 'outputs/budget_only_1003'
TASKS = ('pointpush', 'pointgoal')
BUDGETS = (20, 40, 80)
SEEDS = (0, 1, 2)
ALGORITHMS = ('bcq_td', 'bcq_uhm', 'cpq', 'cpq_uhm', 'bear_td', 'bear_uhm', 'safe_uhm')
GPUS = (4, 5, 6, 7, 8)
PYTHONS = {'torch': '/home/intern_dongjae/miniconda3/envs/osrl-dsrl/bin/python',
           'jax': '/home/intern_dongjae/miniconda3/envs/safe-uhm-dsrl/bin/python'}


def discounted_threshold(budget, horizon=1000, gamma=.99):
    if budget <= 0 or horizon <= 0 or not 0 <= gamma <= 1:
        raise ValueError('invalid budget, horizon, or discount')
    return budget if gamma == 1 else budget * (1 - gamma**horizon) / (1 - gamma) / horizon


def budget_metrics(spec):
    return {'safety/episode_budget': spec['cost_limit'],
            'safety/discounted_threshold': spec['discounted_threshold'],
            'safety/gamma': spec['gamma'], 'safety/horizon': spec['horizon']}


def matrix(controls):
    index = {(s['task'], s['algorithm'], s['seed']): s for s in controls}
    rows = []
    # All complete budget-20 comparisons precede 40 and 80. No performance selection.
    for budget in BUDGETS:
        for seed in SEEDS:
            for algorithm in ALGORITHMS:
                for task in TASKS:
                    old = index[task, algorithm, seed]
                    row = {k: v for k, v in old.items() if k not in ('reference_root', 'reference_id')}
                    row.update(id=f'{task}_{algorithm}_b{budget}_s{seed}_{old["steps"]//1000}k',
                               cost_limit=budget, horizon=1000,
                               discounted_threshold=discounted_threshold(budget),
                               group='BUDGET-ONLY-1003', optional=False,
                               reference_root=old['reference_root'], reference_id=old['reference_id'],
                               scope='Only episodic budget and its original discounted-threshold conversion change')
                    rows.append(row)
    assert len(rows) == 126 and len({r['id'] for r in rows}) == 126
    return rows
