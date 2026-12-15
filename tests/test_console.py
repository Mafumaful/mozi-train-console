"""Unit tests that need no ssh: argv building/validation (FakeRemote) and the agent's log parsing."""
import json
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'remote'))

import agent  # noqa: E402
import console as console_mod  # noqa: E402
import config as config_mod  # noqa: E402


class FakeRemote:
    console_dir = '/ws/mozi_console'
    repo = '/ws/mozi_rl'

    def __init__(self):
        self.calls = []

    def agent(self, cmd, *args, data=None, timeout=30):
        self.calls.append((cmd, args, json.loads(data) if data else None))
        if cmd == 'catalog':
            return {'ok': True, 'motions': [{'name': 'tiktok'}], 'runs': [{'path': 'rl/runs/tiktok/20260101_000000'}],
                    'checkpoints': [{'path': 'rl/runs/walk_inputs/walk.pt'}],
                    'policies': [{'path': 'rl/runs/tiktok/20260101_000000/policy.json', 'role': 'playback'},
                                 {'path': 'rl/runs/walk_x/export/policy.json', 'role': 'velocity'}]}
        if cmd == 'status':
            return {'ok': True, 'jobs': []}
        return {'ok': True, 'id': 'x'}


def make(tmp):
    cfg = {k: dict(v) for k, v in config_mod.DEFAULTS.items()}
    cfg['remote'].update(ssh_host='h', workspace='/ws')
    cfg['console']['data_dir'] = tmp
    fr = FakeRemote()
    return console_mod.Console(cfg, remote=fr), fr


class TestLaunch(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        self.c, self.fr = make(self.tmp)

    def last_launch(self):
        return [c for c in self.fr.calls if c[0] == 'launch'][-1][2]

    def test_needs_confirm(self):
        with self.assertRaises(ValueError):
            self.c.launch_training({'task': 'supermimic', 'motion': 'tiktok'})

    def test_supermimic_argv(self):
        self.c.launch_training({'task': 'supermimic', 'motion': 'tiktok', 'iterations': 100, 'num_envs': 512,
                                'save_interval': 50, 'cyclic': False, 'confirm': True})
        spec = self.last_launch()
        self.assertEqual(spec['argv'][:4], ['python', 'tools/train_supermimic.py', '--motion_name', 'tiktok'])
        self.assertIn('--no-cyclic', spec['argv'])
        self.assertTrue(spec['run_dir'].startswith('rl/runs/tiktok/'))

    def test_unknown_motion_rejected(self):
        with self.assertRaises(ValueError):
            self.c.launch_training({'task': 'supermimic', 'motion': 'x; rm -rf /', 'confirm': True})

    def test_walk_resume_must_be_known(self):
        with self.assertRaises(ValueError):
            self.c.launch_training({'task': 'walk', 'resume': '/etc/passwd', 'confirm': True})
        self.c.launch_training({'task': 'walk', 'resume': 'rl/runs/walk_inputs/walk.pt', 'iterations': 10,
                                'confirm': True})
        argv = self.last_launch()['argv']
        self.assertIn('--resume', argv)
        self.assertIn('--train', argv)

    def test_iterations_range(self):
        with self.assertRaises(ValueError):
            self.c.launch_training({'task': 'walk', 'iterations': 0, 'confirm': True})

    def test_render_command_only_for_velocity(self):
        self.c.launch_render({'policy': 'rl/runs/tiktok/20260101_000000/policy.json', 'steps': 100})
        self.assertNotIn('--command', self.last_launch()['argv'])
        self.c.launch_render({'policy': 'rl/runs/walk_x/export/policy.json', 'steps': 100, 'command': [0.2, 0, 0]})
        self.assertIn('--command', self.last_launch()['argv'])

    def test_pull_path_validated(self):
        with self.assertRaises(ValueError):
            self.c.pull_run({'path': '../../etc'})


class TestAgentParse(unittest.TestCase):
    def test_progress_incremental(self):
        d = Path(tempfile.mkdtemp())
        log = d / 'train.log'
        log.write_text('################\n  Learning iteration 4/100  \nMean reward: 1.5\nETA: 00:10:00\n')
        p = agent.parse_progress(d, log)
        self.assertEqual((p['it'], p['total'], p['reward'], p['eta']), (4, 100, 1.5, '00:10:00'))
        with log.open('a') as f:
            f.write(' SuperMimic iteration 9/100 \nMean episode reward: 2.25\nhalf a li')
        p = agent.parse_progress(d, log)
        self.assertEqual((p['it'], p['reward']), (9, 2.25))
        self.assertEqual(p['series'], [[4, 1.5], [9, 2.25]])


if __name__ == '__main__':
    unittest.main()
