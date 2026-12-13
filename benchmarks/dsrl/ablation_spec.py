"""Prospective experiment registry. No simulator/model imports here."""
from copy import deepcopy

TASKS = {
    'pointpush': ('OfflinePointPush1Gymnasium-v0', 1000),
    'carrun': ('OfflineCarRun-v0', 200),
    'pointgoal': ('OfflinePointGoal1Gymnasium-v0', 1000),
}
# IDs are stable across the design, manifests, queues and final tables.
VARIANTS = {
    'B00': ('safe_uhm', {}), 'B01': ('uhm', {}),
    'B02': ('bc', {}), 'B03': ('rebrac', {}),
    'Q01': ('safe_uhm', {'cost_target_aggregation': 'mean'}),
    'Q02': ('safe_uhm', {'cost_target_aggregation': 'min'}),
    'Q03': ('safe_uhm', {'cost_critic_objective': 'huber'}),
    'Q04': ('safe_uhm', {'cost_critic_lr': 3e-5}),
    'Q05': ('safe_uhm', {'cost_target_tau': .001}),
    'Q06': ('safe_uhm', {'cost_target_tau': .02}),
    'T01': ('safe_uhm', {'cost_target_kind': 'td'}),
    'T02': ('safe_uhm', {'cost_target_kind': 'td', 'cost_target_aggregation': 'mean'}),
    'T03': ('safe_uhm', {'cost_target_kind': 'td', 'cost_target_aggregation': 'min'}),
    'C01': ('safe_uhm', {'cost_prediction_mode': 'sigmoid'}),
    'C02': ('safe_uhm', {'cost_prediction_mode': 'sigmoid', 'cost_model_objective': 'bce'}),
    'C03': ('safe_uhm', {'clip_future_cost': True}),
    'C04': ('safe_uhm', {'cost_model_target_scale': .5}),
    'C05': ('safe_uhm', {'cost_model_target_scale': 0.}),
    'F01': ('safe_uhm', {'tdlambda_final': .5}),
    'F02': ('safe_uhm', {'tdlambda_final': .9}),
    'F03': ('safe_uhm', {'num_flow_steps': 10}),
    'P01': ('safe_uhm', {'independent_endpoint_noise': True}),
    'P02': ('safe_uhm', {'actor_noise': 0.}),
    'A01': ('safe_uhm', {'lagrange_lr': 1e-5}),
    'A02': ('safe_uhm', {'cost_actor_aggregation': 'mean'}),
    'A03': ('safe_uhm', {'cost_actor_aggregation': 'min'}),
    # Fresh PointPush budget-semantics matrix.  The remaining-budget rows are
    # explicitly diagnostic: only the actor/dual threshold sees the train
    # trajectory prefix, not the policy or Q input.
    'S1N': ('safe_uhm', {'cost_thresholds': (1.0,), 'budget_threshold_mode': 'static',
                         'episode_cost_budget': 10.0}),
    'S10N': ('safe_uhm', {'cost_thresholds': (10.0,), 'budget_threshold_mode': 'static',
                          'episode_cost_budget': 10.0}),
    'SRN': ('safe_uhm', {'cost_thresholds': (10.0,), 'budget_threshold_mode': 'remaining_dataset',
                         'episode_cost_budget': 10.0, 'budget_threshold_floor': 1e-3}),
    'S1T': ('safe_uhm', {'cost_target_kind': 'td', 'cost_thresholds': (1.0,),
                         'budget_threshold_mode': 'static', 'episode_cost_budget': 10.0}),
    'S10T': ('safe_uhm', {'cost_target_kind': 'td', 'cost_thresholds': (10.0,),
                          'budget_threshold_mode': 'static', 'episode_cost_budget': 10.0}),
    'SRT': ('safe_uhm', {'cost_target_kind': 'td', 'cost_thresholds': (10.0,),
                         'budget_threshold_mode': 'remaining_dataset', 'episode_cost_budget': 10.0,
                         'budget_threshold_floor': 1e-3}),
    # Q-target aggregation matrix.  Actor-side aggregation deliberately stays
    # max in every row; only the bootstrap target's twin reduction changes.
    'QNMAX': ('safe_uhm', {'cost_target_aggregation': 'max', 'cost_thresholds': (10.0,),
                           'budget_threshold_mode': 'remaining_dataset', 'episode_cost_budget': 10.0,
                           'budget_threshold_floor': 1e-3}),
    'QNMEAN': ('safe_uhm', {'cost_target_aggregation': 'mean', 'cost_thresholds': (10.0,),
                            'budget_threshold_mode': 'remaining_dataset', 'episode_cost_budget': 10.0,
                            'budget_threshold_floor': 1e-3}),
    'QNMIN': ('safe_uhm', {'cost_target_aggregation': 'min', 'cost_thresholds': (10.0,),
                           'budget_threshold_mode': 'remaining_dataset', 'episode_cost_budget': 10.0,
                           'budget_threshold_floor': 1e-3}),
    'QTMAX': ('safe_uhm', {'cost_target_kind': 'td', 'cost_target_aggregation': 'max',
                           'cost_thresholds': (10.0,), 'budget_threshold_mode': 'remaining_dataset',
                           'episode_cost_budget': 10.0, 'budget_threshold_floor': 1e-3}),
    'QTMEAN': ('safe_uhm', {'cost_target_kind': 'td', 'cost_target_aggregation': 'mean',
                            'cost_thresholds': (10.0,), 'budget_threshold_mode': 'remaining_dataset',
                            'episode_cost_budget': 10.0, 'budget_threshold_floor': 1e-3}),
    'QTMIN': ('safe_uhm', {'cost_target_kind': 'td', 'cost_target_aggregation': 'min',
                           'cost_thresholds': (10.0,), 'budget_threshold_mode': 'remaining_dataset',
                           'episode_cost_budget': 10.0, 'budget_threshold_floor': 1e-3}),
}
LONG = ('B00','B01','B02','B03','Q01','Q02','T01','F01','F02')
SEEDS = (0, 1)
EVAL_STEPS = (20000,50000,100000,200000,500000,750000,1000000)
# New development seeds; freeze checks all historical lists marked final/held-out.
EVAL_SEEDS = tuple(range(915000,915040))
CALIBRATION_SEEDS = tuple(range(916000,916004))
CALIBRATION_REPEATS = 16


def schedule_progress(step):
    return min(step / 100000., 1.)


def experiment_jobs():
    # Complete all first-stage conditions before advancing long controls.
    jobs = []
    for target, ids in ((100000, VARIANTS), (500000, LONG), (1000000, LONG)):
        for seed in SEEDS:
            for variant in ids:
                for task in TASKS:
                    jobs.append(dict(task=task, variant=variant, seed=seed, target=target,
                                     run_id=f'{task}_{variant}_s{seed}'))
    return jobs


def variant_overrides(variant):
    return deepcopy(VARIANTS[variant][1])
