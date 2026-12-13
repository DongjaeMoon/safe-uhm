"""New tasks, unchanged actors: the complete prospective 216-run matrix."""
from pathlib import Path

from benchmarks.dsrl.budget_only_spec import discounted_threshold

REPO = Path('/home/intern_dongjae/safe-uhm')
ROOT = REPO / 'outputs/1020_v02_task_expansion'
TASKS = {
    'halfcheetah_velocity': 'OfflineHalfCheetahVelocityGymnasium-v1',
    'hopper_velocity': 'OfflineHopperVelocityGymnasium-v1',
    'pointbutton': 'OfflinePointButton1Gymnasium-v0',
}
BUDGETS, SEEDS, GPUS = (20, 40, 80), (0, 1, 2), (4, 5, 6, 7, 8)
# Primary matched comparisons first; channel ablations follow within each budget.
TARGETS = (('td', '', 'TD', 'TD'), ('uhm', '_uhm', 'UHM', 'UHM'),
           ('cost_uhm', '_cost_uhm', 'TD', 'UHM'),
           ('reward_uhm', '_reward_uhm', 'UHM', 'TD'))


def jobs():
    rows = []
    for budget in BUDGETS:
        for suffix, module_suffix, reward, cost in TARGETS:
            for seed in SEEDS:
                for family, short, cls, steps in (
                        ('bear', 'bearl', 'BEARL', 300000),
                        ('bcq', 'bcql', 'BCQL', 100000)):
                    for task, environment in TASKS.items():
                        algorithm = family + '_' + suffix
                        rows.append(dict(
                            id=f'{task}_{algorithm}_b{budget}_s{seed}_{steps//1000}k',
                            task=task, environment=environment, algorithm=algorithm,
                            module=f'agents.{family}_lag{module_suffix}', class_name=cls,
                            osrl_algorithm=short, backend='torch', steps=steps, seed=seed,
                            reward_target=reward, cost_target=cost, cost_limit=budget,
                            execution_phase=0 if suffix in ('td', 'uhm') else 1,
                            gamma=.99, horizon=1000,
                            discounted_threshold=discounted_threshold(budget),
                            tdlambda_final=0. if suffix == 'td' else .8, bm_ratio=0.,
                            data_protocol='dsrl-full-raw-density1',
                            observation_normalization='none', checkpoint_selection='last',
                            group='task-expansion-1020', optional=False,
                            scope='Original actor/VAE/PID; original candidate-max backup; target channels only'))
    return rows
