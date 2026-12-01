"""Guard the causal comparison against contamination and selective reporting."""
import json
from pathlib import Path
import tempfile
import unittest

from scripts.memory.paired_experiment import paired_statistics, schedule, verify, digest, write_json


class PairedExperimentTest(unittest.TestCase):
    def test_fixed_balanced_schedule_pairs_identical_tasks_and_layouts(self):
        jobs = schedule()
        self.assertEqual(jobs, schedule())
        self.assertEqual(len(jobs), 24)
        self.assertEqual(len({job['id'] for job in jobs}), 24)
        for first, second in zip(jobs[::2], jobs[1::2]):
            self.assertEqual(first['pair'], second['pair'])
            self.assertEqual({first['condition'], second['condition']}, {'empty', 'memory'})
        for task in {job['task'] for job in jobs}:
            firsts = [job for job in jobs[::2] if job['task'] == task]
            self.assertEqual(sum(job['condition'] == 'memory' for job in firsts), 2)
            self.assertEqual({job['layout_index'] for job in firsts}, {0, 1, 2, 3})

    def test_exact_test_handles_negative_effect_and_all_ties(self):
        def rows(outcomes):
            return [dict(pair=str(i), condition=condition, success=success)
                    for i, pair in enumerate(outcomes)
                    for condition, success in zip(('memory', 'empty'), pair)]
        positive = paired_statistics(rows([(True, False)] * 6))
        self.assertEqual(positive['exact_mcnemar_two_sided_p'], .03125)
        negative = paired_statistics(rows([(False, True)] * 6))
        self.assertEqual(negative['success_difference'], -1)
        self.assertEqual(positive['exact_mcnemar_two_sided_p'], negative['exact_mcnemar_two_sided_p'])
        self.assertEqual(paired_statistics(rows([(True, True)] * 6))['exact_mcnemar_two_sided_p'], 1)
        self.assertIsNone(paired_statistics([])['success_difference'])
        with self.assertRaises(ValueError):
            paired_statistics(rows([(True, False)]) * 2)

    def test_audit_rejects_changed_memory_and_manifest(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / 'frozen').mkdir()
            memory = root / 'frozen/task.md'
            memory.write_text('Frozen evidence')
            manifest = {'sources': {}, 'memory_hashes': {'task': digest(memory)}, 'layout_hashes': {}}
            write_json(root / 'manifest.json', manifest)
            (root / 'manifest.sha256').write_text(digest(root / 'manifest.json'))
            self.assertEqual(verify(root), manifest)
            memory.write_text('Edited after seeing test failure')
            with self.assertRaisesRegex(ValueError, 'Frozen memory changed'):
                verify(root)
            (root / 'manifest.json').write_text(json.dumps({**manifest, 'changed': True}))
            with self.assertRaisesRegex(ValueError, 'Manifest changed'):
                verify(root)


if __name__ == '__main__':
    unittest.main()
