"""W&B + local metrics for new runs. Online failures never silently go offline."""
import atexit
from contextlib import contextmanager
import hashlib
import json
import os
from pathlib import Path
import random
import subprocess
import sys
import time

import numpy as np


@contextmanager
def preserve_rng():
    py, np_state = random.getstate(), np.random.get_state()
    torch = sys.modules.get('torch')
    cpu = torch.get_rng_state() if torch is not None else None
    cuda = (torch.cuda.get_rng_state_all() if torch is not None
            and torch.cuda.is_initialized() else None)
    try:
        yield
    finally:
        random.setstate(py)
        np.random.set_state(np_state)
        if cpu is not None:
            torch.set_rng_state(cpu)
        if cuda is not None:
            torch.cuda.set_rng_state_all(cuda)


def distribution(name, values):
    """Detached summaries only; no stochastic sampling or gradients."""
    if hasattr(values, 'detach'):
        values = values.detach().cpu().numpy()
    x = np.asarray(values, dtype=np.float64).reshape(-1)
    if not len(x) or not np.isfinite(x).all():
        raise FloatingPointError(f'nonfinite/empty diagnostic: {name}')
    out = {'mean': x.mean(), 'std': x.std(), 'min': x.min(), 'max': x.max(),
           'negative_fraction': (x < 0).mean()}
    out.update(zip(('p10', 'p50', 'p90', 'p99'), np.quantile(x, (.1, .5, .9, .99))))
    return {f'{name}/{k}': float(v) for k, v in out.items()}


def require_wandb_credentials():
    import netrc
    from urllib.parse import urlparse
    host = urlparse(os.environ.get('WANDB_BASE_URL', 'https://api.wandb.ai')).hostname
    try:
        auth = netrc.netrc().authenticators(host)
    except (OSError, netrc.NetrcParseError):
        auth = None
    if not os.environ.get('WANDB_API_KEY') and not (auth and auth[2]):
        raise RuntimeError('W&B login required before training. Run wandb login in the '
                           'safe-uhm-dsrl environment; do not put the API key in config or logs.')


class RunMetrics:
    def __init__(self, directory, name, config, *, project='safe-uhm', entity=None,
                 group=None, mode='online'):
        if mode not in ('online', 'offline'):
            raise ValueError('new runs must record W&B; mode must be online or explicit offline')
        self.directory = Path(directory).resolve()
        self.directory.mkdir(parents=True, exist_ok=True)
        self.closed = False
        self.process = None
        # Each output directory has a stable run ID across checkpoint resumes.
        self.run_id = hashlib.sha256(str(self.directory).encode()).hexdigest()[:16]
        if mode == 'online':
            require_wandb_credentials()
        settings = dict(project=project, entity=entity, group=group, name=name,
                        id=self.run_id, mode=mode, directory=str(self.directory), config=config)
        config_path = self.directory / 'WANDB_INIT.json'
        config_path.write_text(json.dumps(settings, indent=2))
        # OSRL pins wandb==0.14.2, which rejects modern API keys. Keep training
        # dependencies intact and stream scalar metrics to the modern SDK.
        python = os.environ.get('SAFEUHM_WANDB_PYTHON',
            '/home/intern_dongjae/miniconda3/envs/safe-uhm-dsrl/bin/python')
        env = dict(os.environ, CUDA_VISIBLE_DEVICES='', WANDB_MODE=mode)
        self.log_file = (self.directory / 'wandb_bridge.log').open('a')
        self.process = subprocess.Popen([python, '-B', '-u', '-m', __name__,
            '--worker', str(config_path)], stdin=subprocess.PIPE, stdout=self.log_file,
            stderr=subprocess.STDOUT, text=True, env=env)
        atexit.register(self.finish)
        ready = self.directory / f'.wandb-ready-{self.process.pid}.json'
        deadline = time.monotonic() + 75
        while not ready.exists():
            if self.process.poll() is not None:
                self.closed = True
                self.log_file.close()
                raise RuntimeError(f'W&B initialization failed; see {self.directory / "wandb_bridge.log"}')
            if time.monotonic() > deadline:
                self.process.terminate()
                self.process.wait(timeout=10)
                self.closed = True
                self.log_file.close()
                raise TimeoutError('W&B initialization timed out; training was not started')
            time.sleep(.1)

    def log(self, step, metrics):
        values = {str(k): float(np.asarray(v).mean()) for k, v in metrics.items()
                  if v is not None and isinstance(v, (int, float, np.number, np.ndarray))}
        if not all(np.isfinite(v) for v in values.values()):
            raise FloatingPointError('nonfinite logged metrics')
        with (self.directory / 'metrics.jsonl').open('a') as stream:
            stream.write(json.dumps({'step': int(step), 'metrics': values}) + '\n')
        if self.process.poll() is not None:
            raise RuntimeError('W&B recording process stopped; refusing untracked training')
        self.process.stdin.write(json.dumps({'train/update': int(step), **values}) + '\n')
        self.process.stdin.flush()

    def finish(self, exit_code=0):
        if not self.closed and self.process is not None:
            if self.process.poll() is None:
                try:
                    self.process.stdin.write(json.dumps({'_finish_exit_code': exit_code}) + '\n')
                    self.process.stdin.close()
                except BrokenPipeError:
                    pass
            self.process.wait(timeout=60)
            self.log_file.close()
            self.closed = True
            if self.process.returncode != 0:
                raise RuntimeError('W&B recording failed; inspect wandb_bridge.log')


def recording_worker(config_path):
    import wandb
    settings = json.loads(Path(config_path).read_text())
    directory = Path(settings.pop('directory'))
    run = wandb.init(**settings, dir=str(directory),
                     resume='allow' if settings['mode'] == 'online' else None,
                     settings=wandb.Settings(init_timeout=60, x_disable_stats=True))
    run.define_metric('train/update')
    run.define_metric('*', step_metric='train/update')
    status = {'id': run.id, 'mode': settings['mode'], 'project': run.project,
              'entity': run.entity, 'url': run.url if settings['mode'] == 'online' else None}
    (directory / 'WANDB.json').write_text(json.dumps(status, indent=2))
    (directory / f'.wandb-ready-{os.getpid()}.json').write_text('{}')
    exit_code = 0
    try:
        for line in sys.stdin:
            item = json.loads(line)
            if '_finish_exit_code' in item:
                exit_code = item['_finish_exit_code']
                break
            run.log(item)
    except BaseException:
        exit_code = 1
        raise
    finally:
        run.finish(exit_code=exit_code)


class OSRLDiagnostics:
    """Observe actual BCQ/BEAR tensors without changing source, RNG, or updates.

    Aggregated q1/q2 are already minima within OSRL's two sub-ensembles.
    Raw head statistics are recorded separately to expose that distinction.
    """
    def __init__(self, model):
        self.model = model
        self.enabled = False
        self.phase = 'unknown'
        self.values = {}
        self.originals = []
        for name, critic in (('qr', model.critic), ('qc', model.cost_critic)):
            self._wrap_predict(critic, name)
            self._wrap_loss(critic, name)
        actor_loss = model.actor_loss

        def observed_actor_loss(*args, **kwargs):
            result = actor_loss(*args, **kwargs)
            if self.enabled:
                self.values['pid/multiplier'] = float(result[1]['loss/lagrangian'])
                self.values['pid/threshold'] = float(model.qc_thres)
                for field in ('error_old', 'error_integral'):
                    self.values.update(distribution(f'pid/{field}', getattr(model.controller, field)))
            return result
        self._replace(model, 'actor_loss', observed_actor_loss)

    def _replace(self, obj, name, wrapper):
        self.originals.append((obj, name, name in obj.__dict__, obj.__dict__.get(name)))
        setattr(obj, name, wrapper)

    def _wrap_predict(self, critic, name):
        predict = critic.predict

        def observed_predict(*args, **kwargs):
            output = predict(*args, **kwargs)
            if self.enabled:
                import torch
                q1, q2, heads1, heads2 = output
                prefix = f'value/{self.phase}/{name}'
                self.values.update(distribution(prefix, torch.minimum(q1, q2)))
                self.values.update(distribution(prefix + '_group_gap', (q1 - q2).abs()))
                for i, head in enumerate([*heads1, *heads2]):
                    self.values.update(distribution(f'{prefix}_head{i}', head))
            return output
        self._replace(critic, 'predict', observed_predict)

    def _wrap_loss(self, critic, name):
        loss = critic.loss

        def observed_loss(target, *args, **kwargs):
            if self.enabled:
                self.values.update(distribution(f'target/{name}', target))
            return loss(target, *args, **kwargs)
        self._replace(critic, 'loss', observed_loss)

    def begin(self, enabled):
        self.enabled = enabled
        self.values = {}

    def close(self):
        for obj, name, existed, value in reversed(self.originals):
            if existed:
                setattr(obj, name, value)
            else:
                delattr(obj, name)
        self.originals.clear()


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--worker', required=True)
    recording_worker(parser.parse_args().worker)
