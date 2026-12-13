"""Shared frozen-policy/data loading; no algorithm selection by measured results."""
from pathlib import Path
import numpy as np
import torch
from torch import nn
from osrl.common.net import SquashedGaussianMLPActor
from agents.fixed_policy_value import PolicyValueTD, PolicyValueUHM
from agents.fixed_policy_value_consistent import PolicyValueConsistent
from benchmarks.dsrl.ablation_io import read_json, sha
from benchmarks.dsrl.overnight_data import load

REPO = Path('/home/intern_dongjae/safe-uhm')
ROOT = REPO / 'outputs/1022_v08_value_accuracy'
TASKS = ('halfcheetah_velocity', 'pointpush', 'pointgoal',
         'hopper_velocity', 'pointbutton', 'carrun')
GAMMA, STEPS, REPEATS, ROLLOUT_STEPS = .99, 300000, 64, 2000
SIGNALS = ('reward', 'cost')


def actor(root, task):
    selection = read_json(Path(root) / 'POLICY_SELECTION.json')[task]
    assert sha(selection['checkpoint']) == selection['checkpoint_sha256']
    assert sha(selection['config']) == selection['config_sha256']
    meta = read_json(Path(root) / 'data' / task / 'manifest.json')
    model = SquashedGaussianMLPActor(meta['observation_dim'], meta['action_dim'], [256, 256], nn.ReLU)
    state = torch.load(selection['checkpoint'], map_location='cpu', weights_only=False)
    weights = state.get('model', state.get('model_state'))
    model.load_state_dict({k[6:]: v for k, v in weights.items() if k.startswith('actor.')})
    if 'step' in state:
        assert state['step'] == selection['updates']
    return model.eval().requires_grad_(False)


def models(root, spec, device):
    policy = actor(root, spec['task'])
    arrays, stats, meta = load(root, spec['task'])
    cls = {'policy_td': PolicyValueTD, 'policy_uhm': PolicyValueUHM,
           'policy_uhm_consistent': PolicyValueConsistent}[spec['algorithm']]
    result = {}
    for i, channel in enumerate(SIGNALS):
        torch.manual_seed(10222000 + 100 * spec['seed'] + i)
        result[channel] = cls(policy, meta['observation_dim'], meta['action_dim'],
                              device=device, statistics=stats, steps=spec['steps'],
                              lr=spec.get('critic_lr', 1e-3))
    return result, arrays


def root_inputs(root, task, device='cpu'):
    portfolio = read_json(Path(root) / 'starts' / task / 'PORTFOLIO.json')
    obs = torch.tensor(np.array([r['observation'] for r in portfolio]), dtype=torch.float32, device=device)
    act = torch.tensor(np.array([r['action'] for r in portfolio]), dtype=torch.float32, device=device)
    return obs, act


def reference_rows(root, task):
    files = sorted((Path(root) / 'references' / task).glob('root_*.json'))
    return [read_json(p) for p in files] if len(files) == 8 else []


def calibration(q, refs, channel):
    means = np.array([r[channel]['mean'] for r in refs])
    variance = np.array([r[channel]['se'] ** 2 for r in refs])
    error = np.asarray(q) - means
    return dict(rmse=float(np.sqrt(np.mean(error ** 2))), mae=float(np.abs(error).mean()),
                bias=float(error.mean()), mc_se_mean=float(np.sqrt(variance).mean()),
                mse_minus_mc_variance=float(np.mean(error ** 2 - variance)),
                predicted_mean=float(np.mean(q)), reference_mean=float(means.mean()))
