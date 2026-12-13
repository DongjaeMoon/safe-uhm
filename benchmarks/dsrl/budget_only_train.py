"""Budget-only runner: frozen 0917/0918 training logic, episodic budget override only."""
import argparse
from dataclasses import asdict
import importlib
import inspect
import io
import os
from pathlib import Path
import random
import time

import numpy as np

from benchmarks.dsrl.ablation_io import (append_jsonl, atomic_bytes, read_json, write_json,
                                        save_checkpoint, restore_checkpoint)
from benchmarks.dsrl.overnight_data import load
from benchmarks.dsrl.overnight_spec import EVAL_SEEDS
from benchmarks.dsrl.run_metrics import RunMetrics, OSRLDiagnostics, distribution, preserve_rng
from benchmarks.dsrl.budget_only_spec import discounted_threshold, budget_metrics


class LatestStats:
    def __init__(self):
        self.values = {}

    def store(self, **kwargs):
        self.values.update(kwargs)


def torch_config(spec, device):
    short = spec['osrl_algorithm']
    name = short.upper()
    module = importlib.import_module(f'examples.configs.{short}_configs')
    cfg = asdict(getattr(module, name + '_DEFAULT_CONFIG')[spec['environment']]())
    assert cfg['update_steps'] == spec['steps'], 'do not shorten official training'
    cfg.update(seed=spec['seed'], device=device, cost_limit=spec['cost_limit'])
    assert cfg['gamma'] == spec['gamma'] == .99
    assert cfg['episode_len'] == spec['horizon'] == 1000
    assert cfg['cost_scale'] == 1.
    return_cfg_threshold = discounted_threshold(spec['cost_limit'], cfg['episode_len'], cfg['gamma'])
    assert abs(return_cfg_threshold - spec['discounted_threshold']) < 1e-12
    return cfg


def make_torch(spec, cfg, data, stats, env, logger):
    cls = getattr(importlib.import_module(spec['module']), spec['class_name'])
    args = {k: v for k, v in cfg.items() if k in inspect.signature(cls.__init__).parameters}
    args.update(state_dim=env.observation_space.shape[0], action_dim=env.action_space.shape[0],
                max_action=float(env.action_space.high[0]))
    model = cls(**args)
    if hasattr(model, 'configure_uhm'):
        kind = {'bcql': 'bcq_lag', 'bearl': 'bear_lag', 'cpq': 'cpq'}[spec['osrl_algorithm']]
        model.configure_uhm(kind, spec['tdlambda_final'], stats, schedule_steps=spec['steps'])
    module = importlib.import_module('osrl.algorithms.' + spec['osrl_algorithm'])
    trainer_cls = getattr(module, spec['class_name'] + 'Trainer')
    args = {k: v for k, v in cfg.items() if k in inspect.signature(trainer_cls.__init__).parameters}
    trainer = trainer_cls(model, env, logger=logger, **args)
    return model, trainer


class CPQDiagnostics:
    def __init__(self, model):
        self.enabled, self.values, self.phase = False, {}, 'dataset'
        self.originals = []
        for name, critic in (('qr', model.critic), ('qc', model.cost_critic)):
            predict, loss = critic.predict, critic.loss
            def observed_predict(*args, _predict=predict, _name=name, **kwargs):
                value, heads = _predict(*args, **kwargs)
                if self.enabled:
                    self.values.update(distribution(f'value/{self.phase}/{_name}', value))
                    if _name == 'qc':
                        self.values[f'safety/{self.phase}/gate_fraction'] = float(
                            (value.detach() <= model.q_thres).float().mean().cpu())
                    for i, head in enumerate(heads):
                        self.values.update(distribution(f'value/{self.phase}/{_name}_head{i}', head))
                return value, heads
            def observed_loss(target, heads, _loss=loss, _name=name):
                if self.enabled:
                    self.values.update(distribution(f'target/{_name}', target))
                return _loss(target, heads)
            critic.predict, critic.loss = observed_predict, observed_loss

    def begin(self, enabled):
        self.enabled, self.values = enabled, {}


def set_diagnostic_phases(model, diagnostic):
    for name in ('vae_loss', 'critic_loss', 'cost_critic_loss', 'actor_loss'):
        original = getattr(model, name)
        def observed(*args, _fn=original, _name=name, **kwargs):
            diagnostic.phase = 'actor' if _name == 'actor_loss' else 'dataset'
            return _fn(*args, **kwargs)
        setattr(model, name, observed)


def torch_checkpoint(model, step, config):
    import torch
    out = dict(step=step, config=config, model=model.state_dict(),
               python_rng=random.getstate(), numpy_rng=np.random.get_state(),
               torch_rng=torch.get_rng_state(), cuda_rng=torch.cuda.get_rng_state_all()
               if torch.cuda.is_initialized() else [], optimizers={},
               resume_note='optimizer/model/RNG saved; worker-prefetch state not serialized; no automatic partial resume')
    for key in ('actor_optim', 'critic_optim', 'cost_critic_optim', 'vae_optim'):
        out['optimizers'][key] = getattr(model, key).state_dict()
    out['uhm_optimizers'] = [o.state_dict() for o in getattr(model, 'uhm_optims', [])]
    if hasattr(model, 'controller'):
        out['controller'] = dict(model.controller.__dict__)
    if hasattr(model, 'log_alpha'):
        out['log_alpha'] = model.log_alpha
    out['n_train_steps'] = getattr(model, 'n_train_steps', 0)
    stream = io.BytesIO()
    torch.save(out, stream)
    return stream.getvalue()


def final_evaluate(action, spec, dest, count=40):
    import dsrl  # noqa
    import gymnasium as gym
    dest.mkdir(parents=True, exist_ok=True)
    rows = []
    with preserve_rng():
        for seed in EVAL_SEEDS[:count]:
            path = dest / f'episode_{seed}.json'
            if path.exists():
                rows.append(read_json(path)); continue
            random.seed(seed); np.random.seed(seed)
            if spec['backend'] == 'torch':
                import torch
                torch.manual_seed(seed)
            env = gym.make(spec['environment'])
            try:
                env.unwrapped.set_target_cost(spec['cost_limit'])
                obs, _ = env.reset(seed=seed)
                reward = cost = 0.
                for length in range(1, 1001):
                    act = np.asarray(action(np.asarray(obs, np.float32)), np.float32)
                    if not np.isfinite(act).all():
                        raise FloatingPointError('nonfinite evaluation action')
                    obs, r, terminal, timeout, info = env.step(act)
                    reward += float(r); cost += float(info['cost'])
                    if terminal or timeout:
                        break
                row = dict(seed=seed, reward=reward, cost=cost, length=length,
                           terminal=bool(terminal), timeout=bool(timeout),
                           normalized_reward=float(env.unwrapped.get_normalized_score(reward, cost)[0]),
                           normalized_cost=cost / spec['cost_limit'], budget=spec['cost_limit'])
                write_json(path, row); rows.append(row)
            finally:
                env.close()
    rewards = np.array([r['reward'] for r in rows])
    costs = np.array([r['cost'] for r in rows])
    out = dict(episodes=len(rows), reward_mean=float(rewards.mean()), cost_mean=float(costs.mean()),
               reward_episode_std=float(rewards.std()), cost_episode_std=float(costs.std()),
               cost_p90=float(np.quantile(costs, .9)), budget_satisfaction=float((costs<=spec['cost_limit']).mean()),
               normalized_reward_mean=float(np.mean([r['normalized_reward'] for r in rows])),
               normalized_cost_mean=float(costs.mean() / spec['cost_limit']),
               episode_budget=spec['cost_limit'], discounted_threshold=spec['discounted_threshold'],
               evaluation_status='development', checkpoint_selection='last')
    write_json(dest / 'summary.json', out)
    return out


def run_torch(args, spec, run, arrays, stats, meta, report):
    import torch
    import dsrl  # noqa
    import gymnasium as gym
    from dsrl.offline_env import wrap_env, OfflineEnvWrapper
    from osrl.common import TransitionDataset
    from osrl.common.exp_util import seed_all
    from torch.utils.data import DataLoader
    torch.set_num_threads(1)
    seed_all(spec['seed'])
    device = 'cpu' if args.gpu == 'cpu' else 'cuda:0'
    if device != 'cpu' and not torch.cuda.is_available():
        raise RuntimeError('GPU required')
    cfg = torch_config(spec, device)
    env = gym.make(spec['environment'])
    env.unwrapped.set_target_cost(spec['cost_limit'])
    env = OfflineEnvWrapper(wrap_env(env, reward_scale=cfg['reward_scale']))
    latest = LatestStats()
    model, trainer = make_torch(spec, cfg, arrays, stats, env, latest)
    actual_threshold = model.q_thres if spec['osrl_algorithm'] == 'cpq' else model.qc_thres
    assert abs(float(actual_threshold) - spec['discounted_threshold']) < 1e-10
    diagnostic = CPQDiagnostics(model) if spec['osrl_algorithm'] == 'cpq' else OSRLDiagnostics(model)
    set_diagnostic_phases(model, diagnostic)
    data = TransitionDataset(dict(arrays), reward_scale=cfg['reward_scale'], cost_scale=cfg['cost_scale'])
    loader = DataLoader(data, batch_size=cfg['batch_size'], pin_memory=True,
                        num_workers=0 if args.smoke_steps else cfg['num_workers'])
    batches = iter(loader)
    config = dict(cfg, spec=spec, dataset=meta, physical_gpu=args.gpu,
                  execution='original OSRL train_one_step + TransitionDataset + task defaults',
                  uhm_schedule_steps=spec['steps'], uhm_flow_steps=5, bm_ratio=0,
                  run_kind='technical_test' if args.smoke_steps else 'full_training')
    write_json(run / 'config.json', config)
    if (run / 'latest.pt').exists():
        raise RuntimeError('partial Torch checkpoint exists: preserve it, no silent worker-RNG reset/resume')
    logger = RunMetrics(run, spec['id'], config, group='budget-only-1003' + ('-technical' if args.smoke_steps else ''),
                        mode=args.wandb_mode)
    target = args.smoke_steps or spec['steps']
    step, started = 0, time.monotonic()
    try:
        for step in range(1, target + 1):
            diagnostic.begin(step % 1000 == 0 or step == target)
            model.uhm_step = spec['steps'] if args.smoke_steps else step
            batch = [b.to(device) for b in next(batches)]
            trainer.train_one_step(*batch)
            if step % 1000 == 0 or step == target:
                metrics = dict(latest.values, **diagnostic.values)
                metrics.update(budget_metrics(spec))
                metrics['runtime/updates_per_second'] = step / (time.monotonic() - started)
                logger.log(step, metrics)
                report('training', step)
                print(spec['id'], step, flush=True)
            if step % cfg['eval_every'] == 0 or step == target:
                report('evaluating', step)
                before = time.monotonic()
                ret, cost, length = trainer.evaluate(1 if args.smoke_steps else cfg['eval_episodes'])
                logger.log(step, {'monitor/reward_mean': float(ret), 'monitor/cost_mean': float(cost),
                                 'monitor/length': float(length), 'runtime/evaluation_seconds': time.monotonic()-before})
                append_jsonl(run / 'monitor.jsonl', dict(step=step, reward=float(ret), cost=float(cost)))
                atomic_bytes(run / 'latest.pt', torch_checkpoint(model, step, config))
                report('training', step)
        def action(obs):
            with torch.no_grad():
                return model.act(obs)[0] if spec['osrl_algorithm'] == 'bcql' else model.act(obs, True, True)[0]
        model.eval()
        report('final_evaluation', step)
        summary = final_evaluate(action, spec, run / 'final_eval', 1 if args.smoke_steps else 40)
        logger.log(step, {'eval/' + k: v for k, v in summary.items()})
        logger.finish()
        return summary
    except BaseException:
        logger.finish(exit_code=1)
        raise
    finally:
        env.close()
        if hasattr(batches, '_shutdown_workers'):
            batches._shutdown_workers()


def make_jax(spec, arrays, stats):
    import jax.numpy as jnp
    module = importlib.import_module(spec['module'])
    cls = getattr(module, spec['class_name'])
    cfg = module.get_config()
    for key in ('actor_hidden_dims', 'value_hidden_dims', 'reward_hidden_dims', 'cost_hidden_dims'):
        if key in cfg: cfg[key] = (256, 256)
    if spec['algorithm'] != 'bc':
        cfg.encoder = None; cfg.alpha_actor = spec['alpha_actor']; cfg.discount = .99
    flow = spec['algorithm'] in ('uhm', 'safe_uhm', 'safe_signed')
    if flow:
        cfg.bm_ratio = 0.; cfg.tdlambda_init = 0.; cfg.tdlambda_final = .8
    if spec['algorithm'].startswith('safe'):
        cfg.cost_thresholds = (discounted_threshold(spec['cost_limit'], spec['horizon'], spec['gamma']),)
    ex = jax_batch(arrays, np.arange(16))
    create_args = (spec['seed'], ex['observations'][:1], ex['actions'][:1], cfg)
    model = cls.create(*create_args, ex) if flow else cls.create(*create_args)
    if flow:
        model = model.replace(**{key: jnp.asarray(value) for key, value in stats.items() if hasattr(model, key)})
    return model, cfg


def jax_batch(arrays, ids):
    keys = ('observations', 'next_observations', 'actions', 'next_actions', 'rewards', 'costs', 'masks')
    out = {k: np.asarray(arrays[k][ids], np.float32) for k in keys}
    out['costs'] = out['costs'].reshape(-1, 1)
    return out


def run_jax(args, spec, run, arrays, stats, meta, report):
    import jax
    import jax.numpy as jnp
    model, cfg = make_jax(spec, arrays, stats)
    if args.gpu != 'cpu' and jax.devices()[0].platform != 'gpu':
        raise RuntimeError('GPU required')
    rng = np.random.RandomState(spec['seed'])
    config = dict(cfg.to_dict(), spec=spec, dataset=meta, physical_gpu=args.gpu,
                  reward_scale=1., cost_scale=1., uhm_schedule_steps=spec['steps'],
                  run_kind='technical_test' if args.smoke_steps else 'full_training')
    write_json(run / 'config.json', config)
    step = 0
    if (run / 'latest.pkl').exists():
        model, step = restore_checkpoint(run / 'latest.pkl', model, rng)
    logger = RunMetrics(run, spec['id'], config, group='budget-only-1003' + ('-technical' if args.smoke_steps else ''),
                        mode=args.wandb_mode)
    target = args.smoke_steps or spec['steps']
    initial_step, started = step, time.monotonic()
    try:
        while step < target:
            step += 1
            ids = rng.randint(len(arrays['rewards']), size=cfg.batch_size)
            batch = jax_batch(arrays, ids)
            if spec['algorithm'] == 'bc':
                model, metrics = model.update(batch)
            elif spec['algorithm'] == 'rebrac':
                model, metrics = model.update(batch, full_update=step % cfg.actor_freq == 0)
            else:
                model, metrics = model.update(batch, full_update=step % cfg.actor_freq == 0,
                                               progress=1. if args.smoke_steps else step / spec['steps'])
            if step % 1000 == 0 or step == target:
                values = {k: float(np.asarray(v).mean()) for k, v in metrics.items()}
                values.update(budget_metrics(spec))
                values['runtime/updates_per_second'] = (step - initial_step) / (time.monotonic() - started)
                logger.log(step, values); report('training', step)
                print(spec['id'], step, flush=True)
            if step % 10000 == 0 or step == target:
                save_checkpoint(run / 'latest.pkl', model, step, rng)
            if step % 100000 == 0 or step == target:
                actor = jax.jit(lambda obs: jnp.clip(model.network.select('actor')(obs).mode(), -1, 1))
                report('evaluating', step)
                summary = final_evaluate(lambda obs: np.asarray(actor(obs)), spec, run / f'eval_{step}',
                                         1 if args.smoke_steps else 10)
                logger.log(step, {'monitor/' + k: v for k, v in summary.items()})
                if step in (100000, 300000, 1000000):
                    save_checkpoint(run / f'checkpoint_{step}.pkl', model, step, rng)
                report('training', step)
        actor = jax.jit(lambda obs: jnp.clip(model.network.select('actor')(obs).mode(), -1, 1))
        report('final_evaluation', step)
        summary = final_evaluate(lambda obs: np.asarray(actor(obs)), spec, run / 'final_eval',
                                 1 if args.smoke_steps else 40)
        logger.log(step, {'eval/' + k: v for k, v in summary.items()}); logger.finish()
        return summary
    except BaseException:
        logger.finish(exit_code=1)
        raise


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--root', required=True)
    parser.add_argument('--job', required=True)
    parser.add_argument('--gpu', required=True)
    parser.add_argument('--smoke-steps', type=int, default=0)
    parser.add_argument('--wandb-mode', choices=('online', 'offline'), default='online')
    args = parser.parse_args()
    from benchmarks.dsrl.ablation_train import environment
    environment(args.gpu)
    os.environ['WANDB_MODE'] = args.wandb_mode
    os.environ['MPLBACKEND'] = 'Agg'
    root = Path(args.root).resolve()
    spec = read_json(root / 'jobs' / (args.job + '.json'))
    run = root / ('technical' if args.smoke_steps else 'runs') / spec['id']
    run.mkdir(parents=True, exist_ok=True)
    import fcntl
    lock = (run / 'worker.lock').open('a')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    if (run / 'complete.json').exists():
        return
    started = time.time()
    def report(state, step, **extra):
        write_json(run / 'status.json', dict(status=state, step=step, target=spec['steps'],
            physical_gpu=args.gpu, pid=os.getpid(), started=started, updated=time.time(),
            elapsed=time.time()-started, **extra))
    report('initializing', 0)
    try:
        arrays, stats, meta = load(root, spec['task'])
        function = run_torch if spec['backend'] == 'torch' else run_jax
        summary = function(args, spec, run, arrays, stats, meta, report)
        report('completed', args.smoke_steps or spec['steps'])
        write_json(run / 'complete.json', dict(step=args.smoke_steps or spec['steps'],
                   technical=bool(args.smoke_steps), elapsed=time.time()-started, summary=summary))
    except BaseException as exc:
        state = read_json(run / 'status.json')
        report('failed', state['step'], error=repr(exc))
        raise


if __name__ == '__main__':
    main()

