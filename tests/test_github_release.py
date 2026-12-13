"""Reject corrupt evidence and accidental private files before a release is shared."""
import csv
import hashlib
import json
from pathlib import Path
import tempfile
import unittest

from tools.verification.verify_release import verify


class GithubReleaseTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        folder = self.root / 'docs/evidence'
        folder.mkdir(parents=True)
        self.runs, self.episodes = [], []
        for task in ('pointpush', 'pointgoal', 'halfcheetah_velocity'):
            for algorithm in ('bcq_td', 'bcq_uhm', 'bear_td', 'bear_uhm'):
                for seed in range(10):
                    self.runs.append(dict(task=task, algorithm=algorithm, seed=seed, reward=2., cost=3.))
                    self.episodes.extend(dict(task=task, algorithm=algorithm, training_seed=seed,
                                              seed=r, reward=2., cost=3.) for r in range(915000, 915040))
        self.write('POSTER_POLICY_RUNS.csv', self.runs)
        self.write('POLICY_EPISODES.csv', self.episodes)
        self.seal()

    def write(self, name, rows):
        with (self.root / 'docs/evidence' / name).open('w', newline='') as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)

    def seal(self):
        files = {str(p.relative_to(self.root)): hashlib.sha256(p.read_bytes()).hexdigest()
                 for p in self.root.rglob('*') if p.is_file() and p.name != 'RELEASE_MANIFEST.json'}
        (self.root / 'RELEASE_MANIFEST.json').write_text(json.dumps(dict(files=files)))

    def test_complete_evidence(self):
        self.assertEqual(verify(self.root)['episodes'], 4800)

    def test_git_checkout_metadata_is_ignored(self):
        metadata = self.root / '.git'
        metadata.mkdir()
        (metadata / 'config').write_text('[core]\n\trepositoryformatversion = 0\n')
        self.assertEqual(verify(self.root)['episodes'], 4800)

    def test_modified_bytes_rejected(self):
        with (self.root / 'docs/evidence/POLICY_EPISODES.csv').open('a') as stream:
            stream.write('unexpected')
        with self.assertRaises(AssertionError):
            verify(self.root)

    def test_resealed_incorrect_mean_rejected(self):
        self.episodes[0]['cost'] = 30.
        self.write('POLICY_EPISODES.csv', self.episodes)
        self.seal()
        with self.assertRaises(AssertionError):
            verify(self.root)

    def test_resealed_duplicate_reset_rejected(self):
        self.episodes[0]['seed'] = self.episodes[1]['seed']
        self.write('POLICY_EPISODES.csv', self.episodes)
        self.seal()
        with self.assertRaises(AssertionError):
            verify(self.root)

    def test_unlisted_private_file_rejected(self):
        (self.root / 'private_chat.jsonl').write_text('private fixture')
        with self.assertRaises(AssertionError):
            verify(self.root)


if __name__ == '__main__':
    unittest.main()
