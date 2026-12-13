"""Readable prospective registry. No model imports, no launches."""
from itertools import product

TASKS = {
    'pointpush': 'OfflinePointPush1Gymnasium-v0',
    'pointgoal': 'OfflinePointGoal1Gymnasium-v0',
}
SEEDS = (0, 1, 2)
EVAL_SEEDS = tuple(range(915000, 915040))
ROOT = '/home/intern_dongjae/safe-uhm/outputs/overnight_full_0917'
PYTHONS = {
    'torch': '/home/intern_dongjae/miniconda3/envs/osrl-dsrl/bin/python',
    'jax': '/home/intern_dongjae/miniconda3/envs/safe-uhm-dsrl/bin/python',
}
# module, class, backend, full update budget, underlying OSRL algorithm
AGENTS = {
    'bcq_td': ('agents.bcq_lag', 'BCQL', 'torch', 100000, 'bcql'),
    'bcq_uhm': ('agents.bcq_lag_uhm', 'BCQL', 'torch', 100000, 'bcql'),
    'cpq': ('osrl.algorithms.cpq', 'CPQ', 'torch', 100000, 'cpq'),
    'bc': ('agents.bc', 'BCAgent', 'jax', 1000000, None),
    'rebrac': ('agents.rebrac', 'ReBRACAgent', 'jax', 1000000, None),
    'uhm': ('agents.uhm', 'UHMAgent', 'jax', 1000000, None),
    'safe_uhm': ('agents.safe_uhm', 'SafeUHMAgent', 'jax', 1000000, None),
    'safe_signed': ('agents.safe_uhm_signed', 'SafeUHMAgent', 'jax', 1000000, None),
    'bcq_reward_uhm': ('agents.bcq_lag_reward_uhm', 'BCQL', 'torch', 100000, 'bcql'),
    'bcq_cost_uhm': ('agents.bcq_lag_cost_uhm', 'BCQL', 'torch', 100000, 'bcql'),
    'bcq_td_nonnegative': ('agents.bcq_lag_nonnegative', 'BCQL', 'torch', 100000, 'bcql'),
    'bcq_uhm_nonnegative': ('agents.bcq_lag_uhm_nonnegative', 'BCQL', 'torch', 100000, 'bcql'),
    'bear_td': ('agents.bear_lag', 'BEARL', 'torch', 300000, 'bearl'),
    'bear_uhm': ('agents.bear_lag_uhm', 'BEARL', 'torch', 300000, 'bearl'),
}


def matrix():
    rows = []
    groups = [
        ('TU', 0, ('bcq_td', 'bcq_uhm'), tuple(TASKS), (.1,)),
        ('BS', 1, ('bc', 'rebrac', 'uhm', 'cpq'), tuple(TASKS), (.1,)),
        ('A', 2, ('safe_uhm',), ('pointpush',), (.1 / 3, .1, .3)),
        ('L', 2, ('safe_signed',), ('pointpush',), (.1,)),
        ('X1', 3, ('bcq_reward_uhm', 'bcq_cost_uhm'), ('pointpush',), (.1,)),
        ('X2', 4, ('bcq_td_nonnegative', 'bcq_uhm_nonnegative'), ('pointpush',), (.1,)),
        ('X3', 5, ('bear_td', 'bear_uhm'), tuple(TASKS), (.1,)),
    ]
    for group, priority, algorithms, tasks, alphas in groups:
        for seed, task, algorithm, alpha in product(SEEDS, tasks, algorithms, alphas):
            module, cls, backend, steps, osrl = AGENTS[algorithm]
            suffix = f'_a{alpha:.8g}' if algorithm.startswith('safe') else ''
            ident = f'{task}_{algorithm}{suffix}_s{seed}_{steps // 1000}k'
            rows.append(dict(id=ident, group=group, priority=priority, task=task,
                environment=TASKS[task], seed=seed, algorithm=algorithm, module=module,
                class_name=cls, backend=backend, steps=steps, osrl_algorithm=osrl,
                alpha_actor=alpha, tdlambda_final=.8 if 'uhm' in algorithm or algorithm=='safe_signed' else 0.,
                bm_ratio=0., gamma=.99, cost_limit=10, observation_normalization='none',
                data_protocol='dsrl-full-raw-density1', checkpoint_selection='last',
                optional=priority >= 3))
    return rows


if __name__ == '__main__':
    import json
    print(json.dumps(matrix(), indent=2))
