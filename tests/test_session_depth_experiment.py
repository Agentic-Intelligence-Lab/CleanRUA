"""Frozen matrix and one-job launch checks; no simulation or actor is started."""
from collections import Counter
import contextlib
import io
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest import mock

from scripts.geometry import session_depth_experiment as experiment


class ExperimentTest(unittest.TestCase):
    def prepare(self, directory):
        root, native = Path(directory) / 'experiment', Path(directory) / 'native'
        layouts = native / 'Assets/Eval_Layout/RoboDojo/arx_x5/0'
        layouts.mkdir(parents=True)
        for task in ('stack_blocks', 'stack_bowls', 'insert_tubes', 'fill_egg_holder'):
            for number in range(20, 25):
                (layouts / f'{task}_{number}.json').write_text('{}')
        with mock.patch.object(experiment.subprocess, 'check_output', side_effect=['commit\n', '']), \
                contextlib.redirect_stdout(io.StringIO()):
            experiment.prepare(root, native, 'curobo')
        return root

    def test_matrix_and_frozen_sources_are_verified(self):
        with tempfile.TemporaryDirectory() as directory:
            root = self.prepare(directory)
            plan = experiment.verify(root)
            self.assertEqual(len(plan['jobs']), 120)
            groups = Counter((j['task'], j['family'], j['condition']) for j in plan['jobs'])
            self.assertEqual(set(groups.values()), {5})
            self.assertFalse(plan['http_model_equivalent'])
            source = root / 'source/cleanrua/experimental/direct_depth_robodojo.py'
            source.write_text(source.read_text() + '\n# changed')
            with self.assertRaisesRegex(ValueError, 'Frozen source changed'):
                experiment.verify(root)

    def test_launch_requires_isolated_mailbox_and_never_reuses_trial(self):
        with tempfile.TemporaryDirectory() as directory:
            root = self.prepare(directory)
            job = next(j for j in experiment.verify(root)['jobs'] if j['condition'] == 'rgb')
            with mock.patch.object(experiment.subprocess, 'run', return_value=SimpleNamespace(returncode=0)) as launch:
                self.assertEqual(experiment.run(root, job['id']), 0)
                command = launch.call_args.args[0]
                self.assertEqual(command[command.index('--context-mode') + 1], 'isolated')
                self.assertIn('--no-depth-images', command)
                self.assertIn('--no-depth-queries', command)
                self.assertEqual(launch.call_args.kwargs['cwd'], root / 'source')
                with self.assertRaises(FileExistsError):
                    experiment.run(root, job['id'])
                self.assertEqual(launch.call_count, 1)
            with contextlib.redirect_stdout(io.StringIO()):
                experiment.audit(root)
            report = json.loads((root / 'audit.json').read_text())
            self.assertEqual(report['completed'], 0)  # A zero process exit without a result is not a completed trial.
            self.assertFalse(report['context_isolation_proven'])


if __name__ == '__main__':
    unittest.main()
