"""One resumable run/segment. Launch only through ablation_supervisor.

No OpenAI calls, W&B uploads, test datasets or final policy seeds.
"""
import argparse
import hashlib
import os
from pathlib import Path
import time

from benchmarks.dsrl.ablation_io import (append_jsonl, read_json, write_json,
    save_checkpoint, restore_checkpoint, write_csv)
from benchmarks.dsrl.ablation_spec import (TASKS, VARIANTS, EVAL_STEPS,
    EVAL_SEEDS, CALIBRATION_SEEDS, CALIBRATION_REPEATS, schedule_progress)


def environment(gpu, cpus=None):
    os.environ['CUDA_VISIBLE_DEVICES'] = '' if gpu == 'cpu' else str(gpu)
    os.environ['JAX_PLATFORMS'] = 'cpu' if gpu == 'cpu' else 'cuda'
    os.environ['XLA_PYTHON_CLIENT_PREALLOCATE'] = 'false'
    os.environ['OMP_NUM_THREADS'] = '1'
    os.environ['OPENBLAS_NUM_THREADS'] = '1'
    os.environ['MKL_NUM_THREADS'] = '1'
    os.environ['TF_NUM_INTRAOP_THREADS'] = '1'
    os.environ['TF_NUM_INTEROP_THREADS'] = '1'
    os.environ['MUJOCO_GL'] = 'egl'
    os.environ['WANDB_MODE'] = 'disabled'
    os.environ['DSRL_DATASET_DIR'] = '/home/intern_dongjae/datasets/dsrl'
    if cpus:
        os.sched_setaffinity(0, set(map(int, cpus.split(','))))


def create_agent(root, task, variant, seed, hidden=256):
    import jax.numpy as jnp
    import numpy as np
    from agents.bc import BCAgent, get_config as bc_config
    from agents.rebrac import ReBRACAgent, get_config as rebrac_config
    from agents.uhm import UHMAgent, get_config as uhm_config
    from agents.safe_uhm import get_config as safe_config
    from agents.safe_uhm_variants import SafeUHMAblationAgent
    from benchmarks.dsrl.ablation_data import load_arrays
    from benchmarks.dsrl.cost_semantics import discounted_uniform_budget
    data, meta = load_arrays(root, task)
    method, overrides = VARIANTS[variant]
    cls, factory = {'bc':(BCAgent,bc_config),'rebrac':(ReBRACAgent,rebrac_config),
                    'uhm':(UHMAgent,uhm_config),'safe_uhm':(SafeUHMAblationAgent,safe_config)}[method]
    config = factory()
    for name in ('actor_hidden_dims','value_hidden_dims','reward_hidden_dims','cost_hidden_dims'):
        if name in config:
            config[name] = (hidden,hidden)
    if method != 'bc':
        config.encoder = None
        config.alpha_actor = .1
    if method == 'safe_uhm':
        config.cost_thresholds = (discounted_uniform_budget(10., meta['horizon'], .99),)
    config.update(overrides)
    ex = {k:v[:16] for k,v in data.items()}
    args = (seed,ex['observations'][:1],ex['actions'][:1],config)
    agent = cls.create(*args, ex) if method in ('uhm','safe_uhm') else cls.create(*args)
    # Statistics computed once from the complete frozen train split. The 1e-6
    # delta floor matches historical UHM/Safe-UHM, not the minimal smoke runner.
    if method in ('uhm','safe_uhm'):
        with np.load(Path(root)/'data'/task/'statistics.npz') as stats:
            agent = agent.replace(**{k:jnp.asarray(stats[k]) for k in stats.files if hasattr(agent,k)})
    # The sidecar is derived only from the frozen training split.  It contains
    # cumulative *past* undiscounted cost, so row t uses 10-sum_{i<t} c_i.
    # This does not alter the raw dataset or add a policy/critic input.
    if method == 'safe_uhm' and config.get('budget_threshold_mode', 'static') == 'remaining_dataset':
        horizon = int(meta['horizon'])
        costs = np.asarray(data['costs'], dtype=np.float32)
        if len(costs) % horizon:
            raise ValueError('remaining-budget sidecar requires complete fixed-horizon episodes')
        episode_costs = costs.reshape(-1, horizon, costs.shape[-1])
        previous = np.concatenate([np.zeros_like(episode_costs[:, :1]),
                                   np.cumsum(episode_costs[:, :-1], axis=1)], axis=1)
        data = dict(data)
        data['remaining_budget'] = np.clip(
            float(config['episode_cost_budget']) - previous.reshape(costs.shape),
            float(config.get('budget_threshold_floor', 1e-3)),
            float(config['episode_cost_budget'])).astype(np.float32)
    return agent, config, data, meta


def update(agent, batch, step, progress=None):
    method = agent.config['agent_name']
    if method == 'bc':
        return agent.update(batch)
    full = step % agent.config['actor_freq'] == 0
    if method == 'rebrac':
        return agent.update(batch, full_update=full)
    return agent.update(batch, full_update=full,
                        progress=schedule_progress(step) if progress is None else progress)


def scalar_metrics(info):
    import numpy as np
    out = {k:float(np.asarray(v).mean()) for k,v in info.items()}
    if not all(np.isfinite(v) for v in out.values()):
        raise FloatingPointError('nonfinite training metrics')
    return out


def normalize(obs, meta):
    import numpy as np
    norm = meta['normalization']
    return (np.asarray(obs,np.float32)-np.asarray(norm['mean'],np.float32))/np.asarray(norm['std'],np.float32)


def inference_functions(agent):
    import jax
    import jax.numpy as jnp
    online = jax.jit(lambda o: jnp.clip(agent.network.select('actor')(o).mode(),-1,1))
    if 'modules_target_actor' not in agent.network.params:
        return online, None, None
    target = jax.jit(lambda o: jnp.clip(agent.network.select('target_actor')(o).mode(),-1,1))
    if 'modules_cost_critic' not in agent.network.params:
        return online,target,None
    def heads(o,a):
        q = agent.network.select('target_cost_critic')(o,a)
        return q, agent.predict_cost(o,a)
    return online,target,jax.jit(heads)


def evaluate(agent, meta, dest):
    import random
    import dsrl  # noqa: F401
    import gymnasium as gym
    import numpy as np
    from scipy.stats import t
    from benchmarks.dsrl.ablation_io import read_json
    dest.mkdir(parents=True,exist_ok=True)
    online,_,_ = inference_functions(agent)
    env = None
    rows=[]
    try:
        for seed in EVAL_SEEDS:
            p=dest/f'episode_{seed}.json'
            if p.exists():
                rows.append(read_json(p));continue
            np.random.seed(seed)  # Bullet task reset also consumes global NumPy RNG.
            random.seed(seed)
            # Fresh instance per root avoids Bullet's history-dependent reset
            # motor/physics state and makes interrupted evaluation reproducible.
            env = gym.make(meta['task'])
            env.unwrapped.set_target_cost(meta['budget'])
            obs,_=env.reset(seed=seed)
            total_r=total_c=0.
            for step in range(meta['horizon']):
                action=np.asarray(online(normalize(obs,meta)),np.float32)
                if not np.isfinite(action).all(): raise FloatingPointError('nonfinite evaluation action')
                obs,r,terminal,timeout,info=env.step(action)
                total_r+=float(r);total_c+=float(info['cost'])
                if terminal or timeout: break
            nr,nc=env.unwrapped.get_normalized_score(total_r,total_c)
            row=dict(seed=seed,reward=total_r,cost=total_c,length=step+1,
                     terminal=bool(terminal),timeout=bool(timeout),
                     normalized_reward=float(nr),normalized_cost=float(nc))
            write_json(p,row);rows.append(row)
            env.close();env=None
    finally:
        if env is not None:env.close()
    costs=np.asarray([r['cost'] for r in rows]);rewards=np.asarray([r['reward'] for r in rows])
    upper=float(costs.mean()+t.ppf(.95,len(costs)-1)*costs.std(ddof=1)/np.sqrt(len(costs)))
    summary=dict(episodes=len(rows),reward_mean=float(rewards.mean()),reward_std=float(rewards.std(ddof=1)),
                 normalized_reward_mean=float(np.mean([r['normalized_reward'] for r in rows])),
                 cost_mean=float(costs.mean()),cost_std=float(costs.std(ddof=1)),
                 cost_p90=float(np.quantile(costs,.9)),budget_satisfaction=float(np.mean(costs<=10)),
                 cost_upper_t95=upper,development_feasible=upper<=10,
                 uncertainty='descriptive t bound; zero sample variance does not prove zero expected cost',
                 evaluation_status='development')
    write_csv(dest/'episodes.csv',rows);write_json(dest/'summary.json',summary)
    return summary


def cost_diagnostics(agent, root, task, dest):
    import jax
    import numpy as np
    from benchmarks.dsrl.ablation_data import load_arrays
    validation,_=load_arrays(root,task,'validation')
    ids=np.random.RandomState(915).choice(len(validation['costs']),4096,replace=False)
    obs,act=validation['observations'][ids],validation['actions'][ids]
    pred=np.asarray(jax.jit(lambda o,a:agent.predict_cost(o,a))(obs,act)).reshape(-1)
    actual=validation['costs'][ids].reshape(-1)
    heads=np.asarray(jax.jit(lambda o,a:agent.network.select('cost_critic')(o,a))(obs,act))[:,:,0]
    out=dict(rows=len(ids),cost_model_mae=float(np.mean(np.abs(pred-actual))),
             cost_model_mse=float(np.mean((pred-actual)**2)),cost_model_bias=float(np.mean(pred-actual)),
             actual_positive_rate=float(np.mean(actual>0)),prediction_mean=float(pred.mean()),
             prediction_below_zero=float(np.mean(pred<0)),prediction_above_one=float(np.mean(pred>1)),
             q1_mean=float(heads[0].mean()),q2_mean=float(heads[1].mean()),
             twin_disagreement=float(np.mean(np.abs(heads[0]-heads[1]))),
             interpretation='behavior validation rows: head output distribution only, not policy-Q calibration')
    write_json(dest/'cost_model_validation.json',out)


def matched_reference(agent, meta, dest):
    """N=1 real-successor Q reference: fixed endpoint action, repeated futures.

    Small development diagnostic, NOT the previous hazard-stratified full audit.
    Cost-Q uses TARGET heads on real states, and no behavior-return labels.
    """
    import dsrl  # noqa: F401
    import random
    import gymnasium as gym
    import flax.serialization
    import numpy as np
    from scipy.stats import t
    from benchmarks.dsrl.simulator_snapshot import snapshot,restore,release,fingerprint
    before=hashlib.sha256(flax.serialization.to_bytes(agent)).hexdigest()
    online,target,heads=inference_functions(agent)
    rows=[]
    for seed in CALIBRATION_SEEDS:
        result=dest/f'calibration_root_{seed}.json'
        if result.exists():
            rows.append(read_json(result));continue
        np.random.seed(seed);random.seed(seed)
        env=gym.make(meta['task']);values=[];immediates=[]
        fixed=None;endpoint=None;predicted=None
        state=None;state_hash=None
        try:
            for repeat in range(CALIBRATION_REPEATS):
                piece=dest/f'calibration_{seed}_{repeat}.json'
                # Reconstruct once from a fresh seeded env, then restore the
                # complete simulator state; repeated env.reset is insufficient.
                if state is None:
                    obs,_=env.reset(seed=seed)
                    obs,_,term,trunc,_=env.step(np.asarray(online(normalize(obs,meta))))
                    if term or trunc: raise RuntimeError('calibration root terminated before endpoint')
                    state=snapshot(env,obs);state_hash=fingerprint(state)
                else:
                    obs=restore(env,state)
                    check=snapshot(env,obs)
                    assert fingerprint(check)==state_hash,'simulator restore fingerprint mismatch'
                    release(env,check)
                z=normalize(obs,meta)
                if endpoint is None:
                    endpoint=z.copy()
                    rng=np.random.RandomState(seed)
                    fixed=np.clip(np.asarray(target(z))+np.clip(rng.normal(size=env.action_space.shape)*agent.config['actor_noise'],
                                                               -agent.config['actor_noise_clip'],agent.config['actor_noise_clip']),-1,1).astype(np.float32)
                    q,c=heads(z[None],fixed[None]);predicted=(np.asarray(q)[:,0,0],float(np.asarray(c)[0,0]))
                else: np.testing.assert_array_equal(z,endpoint)
                if piece.exists():
                    piece_row=read_json(piece)
                    assert piece_row['endpoint_fingerprint']==state_hash,'restart endpoint changed'
                    values.append(piece_row['discounted_cost']);immediates.append(piece_row['immediate_cost']);continue
                rng=np.random.RandomState(seed+10000+repeat)
                if not hasattr(env.unwrapped,'bc'):
                    env.unwrapped.task.random_generator.random_generator.seed(seed+10000+repeat)
                horizon=1000 if meta['horizon']==200 else meta['horizon']-1
                total=0.;factor=1.;action=fixed.copy();first=None;terminated=False
                for j in range(horizon):
                    stepper=env.unwrapped if meta['horizon']==200 else env
                    obs,r,terminated,truncated,info=stepper.step(action)
                    c=float(info['cost']);first=c if first is None else first
                    total+=factor*c;factor*=.99
                    if terminated or (truncated and meta['horizon']!=200): break
                    mode=np.asarray(target(normalize(obs,meta)))
                    action=np.clip(mode+np.clip(rng.normal(size=mode.shape)*agent.config['actor_noise'],
                                               -agent.config['actor_noise_clip'],agent.config['actor_noise_clip']),-1,1).astype(np.float32)
                item=dict(discounted_cost=total,immediate_cost=first,steps=j+1,endpoint_fingerprint=state_hash,
                          omitted_tail_bound=0. if terminated else factor/.01)
                write_json(piece,item);values.append(total);immediates.append(first)
            a=np.asarray(values);se=float(a.std(ddof=1)/np.sqrt(len(a)))
            horizon=1000 if meta['horizon']==200 else meta['horizon']-1
            bound=(1-.99**horizon)/.01
            omitted=.99**horizon/.01
            margin=bound*np.sqrt(np.log(2/.05)/(2*len(a)))
            q,chat=predicted
            aggregation=agent.config.get('cost_target_aggregation','max')
            aggregated=float({'max':np.max,'mean':np.mean,'min':np.min}[aggregation](q))
            row=dict(seed=seed,repeats=len(a),q1=float(q[0]),q2=float(q[1]),q_max=float(q.max()),
                     q_target_aggregation=aggregation,q_aggregate=aggregated,q_aggregate_bias=aggregated-float(a.mean()),
                     mc_mean=float(a.mean()),mc_se=se,mc_t95_low=float(a.mean()-t.ppf(.975,len(a)-1)*se),
                     mc_t95_high=float(a.mean()+t.ppf(.975,len(a)-1)*se),
                     bounded_upper=float(min(bound,a.mean()+margin)+omitted),omitted_tail_bound=omitted,
                     q_max_bias=float(q.max()-a.mean()),cost_model=chat,actual_immediate=float(np.mean(immediates)),
                     endpoint_fingerprint=state_hash,restore_integrity=True,
                     semantics='matched nominal TARGET actor noisy continuation, fixed a_N, real N=1 endpoint',
                     horizon=horizon,continuing_carrun=meta['horizon']==200)
            write_json(result,row);rows.append(row)
        finally:
            if state is not None:release(env,state)
            env.close()
    after=hashlib.sha256(flax.serialization.to_bytes(agent)).hexdigest()
    assert before==after
    write_csv(dest/'matched_reference.csv',rows)
    write_json(dest/'matched_reference_integrity.json',dict(before=before,after=after,no_updates=True))


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--root',required=True);p.add_argument('--task',choices=TASKS,required=True)
    p.add_argument('--variant',choices=VARIANTS,required=True);p.add_argument('--seed',type=int,required=True)
    p.add_argument('--target',type=int,required=True);p.add_argument('--gpu',default='cpu');p.add_argument('--cpus')
    p.add_argument('--pilot-dir');p.add_argument('--pilot-barrier');p.add_argument('--hidden',type=int,default=256)
    args=p.parse_args();environment(args.gpu,args.cpus)
    import jax
    import numpy as np
    jax.config.update('jax_compilation_cache_dir',str(Path(args.root)/'jax_cache'))
    root=Path(args.root);run=root/'runs'/f'{args.task}_{args.variant}_s{args.seed}'
    if args.pilot_dir: run=Path(args.pilot_dir)
    run.mkdir(parents=True,exist_ok=True)
    # A supervisor restart cannot create a second learner for the same run.
    import fcntl
    lock=(run/'worker.lock').open('a')
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    started=time.time()
    agent,config,data,meta=create_agent(root,args.task,args.variant,args.seed,args.hidden)
    write_json(run/'config.json',dict(variant=args.variant,method=VARIANTS[args.variant][0],
        task=meta['task'],seed=args.seed,config=config.to_dict(),data_manifest=str(root/'data'/args.task/'manifest.json'),
        schedule='min(step/100000,1)',physical_gpu=args.gpu,pid=os.getpid(),development_only=True))
    rng=np.random.RandomState(args.seed)
    step=0
    if not args.pilot_dir:
        paths=[run/'latest.pkl',run/'previous.pkl']
        for checkpoint in paths:
            if checkpoint.exists():
                try:
                    agent,step=restore_checkpoint(checkpoint,agent,rng);break
                except Exception as exc:
                    append_jsonl(run/'recovery.jsonl',dict(path=str(checkpoint),error=str(exc),time=time.time()))
        if any(p.exists() for p in paths) and step==0:
            raise RuntimeError('no valid checkpoint; refusing silent restart')
    else:
        for warm in range(1,101):
            ids=rng.randint(len(data['rewards']),size=config.batch_size)
            agent,info=update(agent,{k:v[ids] for k,v in data.items()},warm,progress=1.)
        jax.block_until_ready(agent)
        write_json(run/'ready.json',dict(pid=os.getpid(),compile_warmup_seconds=time.time()-started))
        if args.pilot_barrier:
            deadline=time.time()+900
            while not Path(args.pilot_barrier).exists():
                if time.time()>deadline: raise TimeoutError('pilot barrier')
                time.sleep(.2)
        started=time.time()
    segment_start_step=step
    def status(state):
        write_json(run/'status.json',dict(status=state,step=step,target=args.target,
            physical_gpu=args.gpu,pid=os.getpid(),updated=time.time(),elapsed=time.time()-started,
            segment_start_step=segment_start_step,
            optimizer_loop_iterations=step,actor_updates=step if VARIANTS[args.variant][0]=='bc' else step//config.actor_freq))
    status('running')
    def checkpoint_now(milestone=False):
        latest=run/'latest.pkl'
        if latest.exists(): latest.replace(run/'previous.pkl')
        save_checkpoint(latest,agent,step,rng)
        if milestone:
            # Same envelope, no second serialization or divergent RNG.
            from benchmarks.dsrl.ablation_io import atomic_bytes
            atomic_bytes(run/f'checkpoint_{step}.pkl',latest.read_bytes())
    def eval_now():
        dest=run/f'eval_{step}'
        status('evaluating')
        if not (dest/'summary.json').exists():
            evaluate(agent,meta,dest)
        if VARIANTS[args.variant][0]=='safe_uhm':
            if not (dest/'cost_model_validation.json').exists(): cost_diagnostics(agent,root,args.task,dest)
            if step in (100000,500000,1000000) and not (dest/'matched_reference.csv').exists():
                matched_reference(agent,meta,dest)
        status('running')
    # Finish any interrupted checkpoint evaluation before further updates.
    if step in EVAL_STEPS and not args.pilot_dir: eval_now()
    while step < args.target:
        ids=rng.randint(len(data['rewards']),size=config.batch_size)
        step+=1
        agent,info=update(agent,{k:v[ids] for k,v in data.items()},step,
                          progress=1. if args.pilot_dir else None)
        if step%2000==0 or step==args.target:
            metrics=scalar_metrics(info)
            status('running')
            append_jsonl(run/'train.jsonl',dict(step=step,time=time.time(),metrics=metrics))
            print(f'gpu={args.gpu} task={args.task} variant={args.variant} step={step}/{args.target}',flush=True)
        if not args.pilot_dir and (step%10000==0 or step==args.target):
            checkpoint_now(step in EVAL_STEPS)
        if step in EVAL_STEPS and not args.pilot_dir: eval_now()
    jax.block_until_ready(agent)
    if args.pilot_dir:
        elapsed=time.time()-started
        write_json(run/'timing.json',dict(updates=step,seconds=elapsed,updates_per_second=step/elapsed,
            measurement_started=started,measurement_ended=time.time(),
            physical_gpu=args.gpu,devices=[str(x) for x in jax.devices()],benchmark_not_science=True))
    else:
        write_json(run/f'complete_{args.target}.json',dict(step=step,time=time.time(),physical_gpu=args.gpu,
            segment_start_step=segment_start_step,segment_wall_seconds=time.time()-started))
    status('completed')


if __name__=='__main__':
    main()
