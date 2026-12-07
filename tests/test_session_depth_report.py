"""Failed trials must not disappear from denominators or contaminate successful-pair step comparisons."""
import json
from pathlib import Path
import tempfile
import unittest
from unittest import mock

from scripts.geometry import session_depth_report


class ReportTest(unittest.TestCase):
    def test_failed_error_trial_is_retained_but_not_used_for_success_pair_steps(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            jobs = []
            for number, (layout, condition, success, steps, stop) in enumerate((
                    (20, 'rgb', True, 100, 'native_terminated'),
                    (20, 'depth_image', True, 50, 'native_terminated'),
                    (21, 'rgb', True, 120, 'native_terminated'),
                    (21, 'depth_image', False, 10, 'model_error: ReadError'))):
                job = {'id': f'e{number}', 'task': 'stack_blocks', 'family': 'direct', 'condition': condition,
                       'layout': str(layout), 'pair': f'stack_blocks:direct:{layout}'}
                jobs.append(job)
                path = root / 'episodes' / job['id'] / 'runs' / 'one' / 'result.json'
                path.parent.mkdir(parents=True)
                path.write_text(json.dumps({'success': success, 'score': 100 if success else 0,
                    'native_steps': steps, 'decisions': 5, 'stop_reason': stop, 'tool_errors': {}}))
            with mock.patch.object(session_depth_report, 'verify', return_value={'jobs': jobs}):
                result = session_depth_report.report(root)
            self.assertEqual(result['finished'], 4)
            depth = next(group for group in result['aggregate'] if group['condition'] == 'depth_image')
            self.assertEqual((depth['successes'], depth['finished'], depth['error_terminations_retained']), (1, 2, 1))
            pair = result['paired_comparisons'][0]
            self.assertEqual((pair['pairs'], pair['both_success'], pair['baseline_only_success']), (2, 1, 1))
            self.assertEqual(pair['matched_success_step_change_pct'], -50.)


if __name__ == '__main__':
    unittest.main()
