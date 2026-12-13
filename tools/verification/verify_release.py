"""Verify the published source files and recompute the recorded policy means."""
import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
import statistics


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def csv_rows(path):
    with Path(path).open(newline='') as stream:
        return list(csv.DictReader(stream))


def verify(root):
    root = Path(root).resolve()
    manifest = json.loads((root / 'RELEASE_MANIFEST.json').read_text())
    expected = set(manifest['files']) | {'RELEASE_MANIFEST.json'}
    actual = set()
    for path in root.rglob('*'):
        relative = path.relative_to(root)
        if relative.parts[0] == '.git' or '__pycache__' in relative.parts:
            continue
        if path.is_file() or path.is_symlink():
            actual.add(relative.as_posix())
    assert actual == expected, ('Unexpected/missing release files', actual ^ expected)
    for name, checksum in manifest['files'].items():
        path = root / name
        assert not Path(name).is_absolute() and '..' not in Path(name).parts, name
        assert not path.is_symlink() and root in path.resolve().parents, name
        assert digest(path) == checksum, name
    episodes = csv_rows(root / 'docs/evidence/POLICY_EPISODES.csv')
    runs = csv_rows(root / 'docs/evidence/POSTER_POLICY_RUNS.csv')
    assert len(episodes) == 4800 and len(runs) == 120
    grouped = {}
    for row in episodes:
        key = (row['task'], row['algorithm'], int(row['training_seed']))
        grouped.setdefault(key, []).append(row)
    assert len(grouped) == 120
    cells = {}
    for run in runs:
        cells.setdefault((run['task'], run['algorithm']), []).append(int(run['seed']))
        rows = grouped[run['task'], run['algorithm'], int(run['seed'])]
        assert len(rows) == 40 and sorted(int(r['seed']) for r in rows) == list(range(915000, 915040))
        for signal in ('reward', 'cost'):
            assert math.isclose(statistics.mean(float(r[signal]) for r in rows), float(run[signal]),
                                rel_tol=1e-9, abs_tol=1e-9), (run['task'], signal)
    assert len(cells) == 12 and all(sorted(seeds) == list(range(10)) for seeds in cells.values())
    return dict(passed=True, files=len(manifest['files']), policies=len(runs), episodes=len(episodes))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', nargs='?', type=Path, default=Path('.'))
    args = parser.parse_args()
    print(json.dumps(verify(args.root), indent=2))
