"""Score recorded human and policy trajectories with the final CI metric."""
import argparse
import gzip
import hashlib
import json
from pathlib import Path
import zipfile

from metric import FormalMetric
from native import OvercookedState
from replay import normalize_state, replay


def recorded_episodes(path):
    paths = sorted(path.glob('*.zip')) if path.is_dir() else [path]
    for source in paths:
        if source.suffix == '.zip':
            with zipfile.ZipFile(source) as archive:
                for member in sorted(archive.namelist()):
                    if not member.endswith(('.json', '.json.gz')):
                        continue
                    data = archive.read(member)
                    if member.endswith('.gz'):
                        data = gzip.decompress(data)
                    record = json.loads(data)
                    if isinstance(record, dict) and ('steps' in record or 'ep_states' in record):
                        yield source.name + ':' + member, record, hashlib.sha256(data).hexdigest()
        else:
            data = source.read_bytes()
            if source.suffix == '.gz':
                data = gzip.decompress(data)
            yield source.name, json.loads(data), hashlib.sha256(data).hexdigest()


def score(record):
    if 'steps' not in record:
        metric, validation = replay(record, metric_class=FormalMetric)
        return metric.results(), validation
    steps = record['steps']
    raw = {
        'mdp_params': [{'layout_name': 'counter_circuit', 'cook_time': 20,
                        'num_items_for_soup': 3, 'delivery_reward': 20}],
        'ep_states': [[step['state'] for step in steps[:-1]]],
        'ep_actions': [[step['actions'] for step in steps[:-1]]],
        'ep_rewards': [[step['task_reward'] for step in steps[:-1]]],
    }
    metric, validation = replay(raw, metric_class=FormalMetric)
    if normalize_state(validation['final_state'], len(steps) - 1) != OvercookedState.from_dict(steps[-1]['state']):
        raise ValueError('Recorded terminal state differs from native replay')
    result = metric.results()
    if result['task_reward'] != record['metadata']['task_reward']:
        raise ValueError('Recorded task reward differs from native replay')
    return result, validation


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('input', type=Path, help='Trajectory directory, ZIP, or episode JSON')
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--limit', type=int, help='Optional number of episodes to score')
    parser.add_argument('--include-edges', action='store_true')
    args = parser.parse_args()
    if args.limit is not None and args.limit < 1:
        parser.error('--limit must be positive')
    labels_path = (args.input if args.input.is_dir() else args.input.parent) / 'human_method_labels.json'
    labels = {row['file']: row for row in json.loads(labels_path.read_text())} if labels_path.exists() else {}
    completed = failures = 0
    with args.output.open('x') as output:
        for source, record, digest in recorded_episodes(args.input):
            row = {'source': source, 'input_sha256': digest}
            metadata = record.get('metadata', {})
            row.update({key: metadata[key] for key in (
                'algorithm', 'configuration', 'checkpoint_seed', 'mode', 'episode',
                'player0', 'seed0', 'player1', 'seed1', 'seed') if key in metadata})
            name = source.rsplit('/', 1)[-1].rsplit(':', 1)[-1]
            row.update({key: value for key, value in labels.get(name, {}).items()
                        if key in ('method', 'layout', 'human_id')})
            try:
                result, validation = score(record)
                row.update(status='ok', task_reward=result['task_reward'],
                           constructive=result['constructive'], nonconstructive=result['nonconstructive'],
                           looping=result['looping'], non_goal_reaching=result['irrelevant'],
                           soups=result['soups'], transitions_verified=validation['transitions_verified'])
                if args.include_edges:
                    row['edges'] = result['edges']
            except Exception as error:
                failures += 1
                row.update(status='error', error_type=type(error).__name__, error=str(error))
            output.write(json.dumps(row) + '\n')
            completed += 1
            if completed % 100 == 0:
                print(f'Scored {completed} episodes; {failures} failures', flush=True)
            if args.limit is not None and completed >= args.limit:
                break
    print(f'Wrote {completed} episodes to {args.output}; {failures} failures')
    if failures or not completed:
        raise SystemExit(1)


if __name__ == '__main__':
    main()
