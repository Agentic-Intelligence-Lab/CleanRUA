"""Summarize finished frozen trials, including failed/error trials, with matched-layout step comparisons."""
import argparse
from collections import defaultdict
import csv
import json
import math
from pathlib import Path
import statistics

from scripts.geometry.session_depth_experiment import verify


def report(root):
    plan = verify(root)
    rows, groups, pairs = [], defaultdict(list), defaultdict(dict)
    for job in plan['jobs']:
        episode = root / 'episodes' / job['id']
        paths = list(episode.glob('runs/*/result.json'))
        if len(paths) > 1:
            raise ValueError(f'Multiple results for {job["id"]}')
        if not paths:
            continue
        result = json.loads(paths[0].read_text())
        row = {**job, **{key: result.get(key) for key in (
            'success', 'score', 'native_steps', 'decisions', 'stop_reason', 'depth_queries')}}
        row['tool_errors'] = sum(result.get('tool_errors', {}).values())
        row['error_termination'] = str(result['stop_reason']).startswith(('model_error', 'runtime_error'))
        rows.append(row)
        groups[(job['task'], job['family'], job['condition'])].append(row)
        pairs[job['pair']][job['condition']] = row
    aggregate = []
    for (task, family, condition), trials in sorted(groups.items()):
        aggregate.append({'task': task, 'family': family, 'condition': condition, 'finished': len(trials),
            'successes': sum(bool(t['success']) for t in trials),
            'mean_score': statistics.mean(t['score'] for t in trials),
            'mean_steps_all_trials': statistics.mean(t['native_steps'] for t in trials),
            'mean_decisions_all_trials': statistics.mean(t['decisions'] for t in trials),
            'error_terminations_retained': sum(t['error_termination'] for t in trials)})
    comparisons = []
    for task in sorted({j['task'] for j in plan['jobs']}):
        for family in ('direct', 'cap'):
            for condition in ('depth_image', 'depth_image_points'):
                matched = [(p['rgb'], p[condition]) for p in pairs.values() if 'rgb' in p and condition in p
                           and p['rgb']['task'] == task and p['rgb']['family'] == family]
                if not matched:
                    continue
                baseline_only = sum(bool(a['success']) and not b['success'] for a, b in matched)
                depth_only = sum(bool(b['success']) and not a['success'] for a, b in matched)
                discordant = baseline_only + depth_only
                exact_p = min(1., 2 * sum(math.comb(discordant, k) for k in range(min(baseline_only, depth_only) + 1))
                              / 2 ** discordant) if discordant else 1.
                both = [(a, b) for a, b in matched if a['success'] and b['success']]
                base_steps, depth_steps = (sum(pair[i]['native_steps'] for pair in both) for i in (0, 1))
                comparisons.append({'task': task, 'family': family, 'condition': condition, 'pairs': len(matched),
                    'baseline_only_success': baseline_only, 'depth_only_success': depth_only,
                    'both_success': len(both), 'success_mcnemar_exact_p': exact_p,
                    'matched_success_step_change_pct': 100 * (depth_steps / base_steps - 1) if base_steps else None})
    interruptions = [json.loads(path.read_text()) for path in sorted(
        root.glob('infrastructure_interruptions/*/interruption.json'))]
    summary = {'http_model_equivalent': False, 'planned': len(plan['jobs']), 'finished': len(rows),
               'infrastructure_interruptions': interruptions,
               'errors_are_retained': True, 'aggregate': aggregate, 'paired_comparisons': comparisons,
               'note': 'Incomplete groups are preliminary. Steps compare only matched layouts where both succeeded; '
                       'all finished failures/error terminations remain in success and score denominators.'}
    (root / 'report.json').write_text(json.dumps(summary, indent=2))
    if rows:
        with (root / 'episodes.csv').open('w') as output:
            writer = csv.DictWriter(output, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    return summary


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(report(args.root.resolve()), indent=2))
