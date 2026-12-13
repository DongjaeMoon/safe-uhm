"""Durable, model-independent files for unattended runs."""
import csv
import hashlib
import json
import os
import pickle
from pathlib import Path


def sha(path):
    digest = hashlib.sha256()
    with open(path, 'rb') as f:
        for b in iter(lambda: f.read(8*1024*1024), b''):
            digest.update(b)
    return digest.hexdigest()


def atomic_bytes(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + f'.tmp.{os.getpid()}')
    with temporary.open('wb') as f:
        f.write(data)
        f.flush()
        os.fsync(f.fileno())
    temporary.replace(path)
    fd = os.open(str(path.parent), os.O_DIRECTORY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def write_json(path, obj):
    atomic_bytes(path, (json.dumps(obj, indent=2, sort_keys=True, allow_nan=False)+'\n').encode())


def read_json(path):
    return json.loads(Path(path).read_text())


def append_jsonl(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('a') as f:
        f.write(json.dumps(obj, allow_nan=False)+'\n')
        f.flush()
        os.fsync(f.fileno())


def write_csv(path, rows):
    import io
    rows = list(rows)
    out = io.StringIO()
    keys = list(dict.fromkeys(k for row in rows for k in row))
    if keys:
        w = csv.DictWriter(out, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)
    atomic_bytes(path, out.getvalue().encode())


def save_checkpoint(path, agent, step, numpy_rng):
    import flax.serialization
    body = pickle.dumps(dict(agent=flax.serialization.to_state_dict(agent),
                             step=step, numpy_rng=numpy_rng.get_state()), protocol=4)
    # Checksum is in the same atomic envelope, so crash recovery cannot pair
    # one checkpoint with another checkpoint's RNG or checksum.
    envelope = dict(sha256=hashlib.sha256(body).hexdigest(), payload=body)
    atomic_bytes(path, pickle.dumps(envelope, protocol=4))


def restore_checkpoint(path, agent, numpy_rng):
    import flax.serialization
    envelope = pickle.loads(Path(path).read_bytes())
    if hashlib.sha256(envelope['payload']).hexdigest() != envelope['sha256']:
        raise ValueError('checkpoint checksum mismatch')
    state = pickle.loads(envelope['payload'])
    agent = flax.serialization.from_state_dict(agent, state['agent'])
    numpy_rng.set_state(state['numpy_rng'])
    return agent, int(state['step'])
