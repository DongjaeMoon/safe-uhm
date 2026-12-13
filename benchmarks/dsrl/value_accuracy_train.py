"""Full-budget reward AND cost policy evaluation; actor/PID/VAE never update."""
import argparse
import fcntl
import hashlib
import io
import os
from pathlib import Path
import time
import numpy as np
import torch

from agents.fixed_policy_cost import parameter_hash
from benchmarks.dsrl.ablation_io import append_jsonl, atomic_bytes, read_json, sha, write_json
from benchmarks.dsrl.run_metrics import RunMetrics, distribution, preserve_rng
from benchmarks.dsrl.value_accuracy_common import models, root_inputs, reference_rows, calibration


@torch.no_grad()
def predictions(model, obs, act):
    q1, q2, h1, h2 = model.critic.predict(obs, act)
    return dict(q=model.value(obs, act).cpu().tolist(), q1=q1.cpu().tolist(), q2=q2.cpu().tolist(),
                heads=torch.stack(h1+h2).cpu().tolist())


def run(args):
    root = Path(args.root).resolve()
    spec = next(s for s in read_json(root/'RUN_MANIFEST.json') if s['id'] == args.job)
    folder = root / ('technical' if args.smoke_steps else 'runs') / spec['id']
    folder.mkdir(parents=True, exist_ok=True)
    lock = (folder/'worker.lock').open('a')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    assert not (folder/'latest.pt').exists(), 'Preserve existing checkpoint; no silent restart'
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    device = 'cpu' if args.gpu == 'cpu' else 'cuda:0'
    values, arrays = models(root, spec, device)
    obs, act = root_inputs(root, spec['task'], device)
    actor_hashes = {c: parameter_hash(m.actor) for c, m in values.items()}
    initial = {c: parameter_hash(m.critic) for c, m in values.items()}
    config = dict(spec=spec, physical_gpu=args.gpu, gamma=.99, signal_scaling='raw, reward=1 cost=1',
        data=read_json(root/'data'/spec['task']/'manifest.json'),
        policy=read_json(root/'POLICY_SELECTION.json')[spec['task']],
        protocol_sha256=sha(root/'EXPERIMENT_PROTOCOL.md'), batch_size=512, lr=spec.get('critic_lr', .001),
        hidden=[256,256], ensemble_per_twin=2, aggregation='.75 min + .25 max', tau=.005,
        actor_updates=0, pid_updates=0, vae_updates=0, observation_normalization='none',
        mask='1 - true_terminal, bootstrap at artificial timeout (both signals)',
        uhm_final=spec.get('tdlambda_final', .8), uhm_ramp=spec['steps'], flow_steps=5, winsor=.2, bm=0,
        uhm_fixed_cap=spec.get('fixed_cap'), uhm_embedding_base=spec.get('embedding_base'),
        inherited_delta_mean_composition=('corrected explicitly' if spec['algorithm'] == 'policy_uhm_consistent'
                                          or spec.get('endpoint_composition') == 'corrected'
                                          else 'preserved, not silently repaired'),
        initial_critic_sha256=initial, actor_sha256=actor_hashes,
        run_kind='technical' if args.smoke_steps else 'controlled_frozen_policy_evaluation')
    write_json(folder/'config.json', config)
    rng = np.random.default_rng(10222000 + spec['seed'])
    batch_hash = hashlib.sha256()
    started, logger = time.monotonic(), None
    target = args.smoke_steps or spec['steps']

    def status(phase, step, **extra):
        write_json(folder/'status.json', dict(status=phase, step=step, pid=os.getpid(),
            physical_gpu=args.gpu, elapsed=time.monotonic()-started, updated=time.time(), **extra))

    def evaluate(step):
        with preserve_rng():
            refs = reference_rows(root, spec['task'])
            for channel, model in values.items():
                row = dict(step=step, channel=channel, **predictions(model, obs, act))
                append_jsonl(folder/'predictions.jsonl', row)
                if refs:
                    metrics = calibration(row['q'], refs, channel)
                    logger.log(step, {f'accuracy/{channel}/{k}': v for k,v in metrics.items()})

    def save(step):
        stream = io.BytesIO()
        torch.save(dict(step=step, config=config,
            models={c: m.state_dict() for c,m in values.items()},
            optimizers={c: m.critic_optim.state_dict() for c,m in values.items()},
            flow_optimizers={c: [o.state_dict() for o in getattr(m,'uhm_optims',[])] for c,m in values.items()},
            batch_rng=rng.bit_generator.state, torch_rng=torch.get_rng_state(),
            cuda_rng=torch.cuda.get_rng_state_all() if torch.cuda.is_initialized() else [],
            batch_stream_sha256=batch_hash.hexdigest()), stream)
        atomic_bytes(folder/'latest.pt', stream.getvalue())
        atomic_bytes(folder/'checkpoints'/f'step_{step:06d}.pt', stream.getvalue())

    try:
        status('initializing', 0)
        logger = RunMetrics(folder, spec['id'], config, group=spec.get('wandb_group', 'value-accuracy-1022')+
                            ('-technical' if args.smoke_steps else ''), mode=args.wandb_mode)
        evaluate(0)
        for step in range(1, target+1):
            ids = rng.integers(len(arrays['costs']), size=512)
            batch_hash.update(ids.tobytes())
            b = {k: torch.as_tensor(np.array(arrays[k][ids], dtype=np.float32), device=device)
                 for k in ('observations','next_observations','actions','rewards','costs','terminals')}
            metrics = {}
            for channel, model in values.items():
                result = model.update([b['observations'], b['next_observations'], b['actions'],
                    b[channel+'s'], b['terminals']], spec['steps'] if args.smoke_steps else step)
                metrics.update({channel+'/'+k: v for k,v in result.items()})
            if step % 1000 == 0 or step == target:
                for channel, model in values.items():
                    assert parameter_hash(model.actor) == actor_hashes[channel]
                    value = model.value(b['observations'], b['actions'])
                    metrics.update(distribution('value/'+channel, value))
                    metrics['value/'+channel+'/outside_cost_bound'] = float(((value < 0) | (value > 100)).float().mean()) if channel == 'cost' else 0.
                    metrics['gradient/'+channel+'/l2'] = float(torch.sqrt(sum(
                        p.grad.detach().double().square().sum() for p in model.critic.parameters() if p.grad is not None)))
                metrics['runtime/updates_per_second'] = step/(time.monotonic()-started)
                metrics['integrity/actor_unchanged'] = 1.
                logger.log(step, metrics)
                status('training', step, batch_stream_sha256=batch_hash.hexdigest())
                print(spec['id'], step, metrics['runtime/updates_per_second'], flush=True)
            if step % 10000 == 0 or step == target:
                evaluate(step)
            if step % 25000 == 0 or step == target:
                save(step)
        for model in values.values():
            assert all(p.grad is None for p in model.actor.parameters())
        logger.finish()
        write_json(folder/'complete.json', dict(step=target, technical=bool(args.smoke_steps),
            elapsed=time.monotonic()-started, actor_unchanged=True, actor_sha256=actor_hashes,
            initial_critic_sha256=initial, batch_stream_sha256=batch_hash.hexdigest(),
            checkpoint_sha256=sha(folder/'latest.pt')))
        status('completed', target)
    except BaseException as exc:
        status('failed', locals().get('step',0), error=repr(exc))
        if logger is not None:
            logger.finish(exit_code=1)
        raise


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--root', required=True)
    p.add_argument('--job', required=True)
    p.add_argument('--gpu', required=True)
    p.add_argument('--smoke-steps', type=int, default=0)
    p.add_argument('--wandb-mode', choices=('online','offline'), default='online')
    run(p.parse_args())
