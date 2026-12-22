"""Rebuild the Human Activity table and figure data from native PyOmniTS evidence."""

import argparse
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'asoc'))

import current_ushcn_forecasting as table
from asoc.aggregate_results import discover_runs, read_mapping, sha256_file, sha256_file_set
from experiments.ushcn_efficiency.export import restore_tree
from experiments.human_activity_forecasting.train import DEFAULT_OUTPUT, MODEL_HASH, RUN_KIND

DATASET = 'HumanActivity'
MANIFEST = Path('storage/asoc_dataset_manifests/HumanActivity.json')
SOURCE_RESULTS = Path('storage/results')
SEEDS = table.SEEDS


def checked_run(row, source, protocol):
    name, seed = row['model'], row['seed']
    location = f'{name}, seed {seed}'
    if (row['run_status'], row['status'], row['integrity_status']) != ('complete', 'ok', 'ok'):
        raise ValueError(f'Incomplete or invalid run for {location}')
    root = source / SOURCE_RESULTS
    config_path = root / row['config_path']
    metric_path = root / row['metric_path']
    metadata_path = root / row['metadata_path']
    config = read_mapping(config_path)
    meta = json.loads(metadata_path.read_bytes())
    scores = json.loads(metric_path.read_bytes())
    learned = name != 'LastObservation'
    checkpoints = [root / row['checkpoint_path']] if learned else []
    if (sha256_file(config_path) != row['config_sha256']
            or meta['config_sha256'] != row['config_sha256']
            or sha256_file_set(checkpoints, relative_to=config_path.parent) != row['checkpoint_sha256']
            or sha256_file_set([metric_path], relative_to=config_path.parent) != row['metric_sha256']):
        raise ValueError(f'Configuration, weight or measurement digest mismatch for {location}')
    expected = {'dataset_name': DATASET, 'model_name': name, 'seed': seed, 'seq_len': 3000,
                'pred_len': 300, 'enc_in': 12, 'batch_size': 32, 'missing_rate': 0.0,
                'task_name': 'short_term_forecast', 'is_training': int(learned), 'test_all': 0,
                'train_epochs': 300, 'patience': 10, 'val_interval': 1}
    if name == 'DTAMI_C':
        expected.update(dtami_c_beta=0.5, dtami_c_state_path='causal', d_model=64)
    for k, v in expected.items():
        if config[k] != v:
            raise ValueError(f'Unexpected configuration {k} for {location}')
    for k, v in protocol.items():
        observed = {field: meta[k][field] for field in v} if k == 'hardware' else meta[k]
        if observed != v:
            raise ValueError(f'Inconsistent {k} for {location}')
    if (meta['campaign_id'] != row['launch_record_id'] or meta['source_tree_sha256'] != row['source_tree_sha256']
            or meta['seed'] != seed or meta['run_kind'] != row['run_kind']):
        raise ValueError(f'Inconsistent run identity for {location}')

    launch_path = source / row['launch_record_path']
    launch = json.loads(launch_path.read_bytes())
    cell, = [c for c in launch['cells'] if (c['dataset'], c['model'], c['seed']) == (DATASET, name, seed)]
    if (cell['status'] != 'completed' or cell['exit_code'] != 0 or cell['verification']['status'] != 'passed'
            or launch['source_tree_sha256'] != meta['source_tree_sha256']):
        raise ValueError(f'The native launcher did not verify {location}')
    evidence, = cell['verification']['runs']
    if (source / evidence['run_dir'] != config_path.parent or evidence['metrics'] != scores
            or source / evidence['metric_files'][0] != metric_path):
        raise ValueError(f'Run files disagree with the native evaluation for {location}')
    reload = meta['checkpoint_reload']
    if learned:
        if (reload['strict'] is not True or reload['succeeded'] is not True or reload['missing_keys']
                or reload['unexpected_keys'] or meta['best_validation_sample_count'] != 193):
            raise ValueError(f'Incomplete validation or checkpoint reload for {location}')
    elif meta['trainable_parameters'] != 0 or reload['required']:
        raise ValueError('Persistence must be parameter-free')

    measured = {}
    for key in table.METRICS:
        if not learned and key.startswith('training_'):
            if row[key] not in ('', None) or meta.get(key) is not None:
                raise ValueError(f'Unexpected persistence training measurement: {key}')
            measured[key] = None
        else:
            raw = scores[key] if key in ('MSE', 'MAE') else meta[key]
            if raw != float(row[key]) or raw < 0:
                raise ValueError(f'Ledger and raw {key} differ for {location}')
            measured[key] = raw / 2**20 if key in table.MEMORY else raw
    for key in ('trainable_parameters', 'total_parameters'):
        if meta[key] != int(row[key]):
            raise ValueError(f'Parameter count mismatch for {location}')
    keys = ('seed', 'campaign', 'run_kind', 'launch_record_id', 'source_tree_sha256', 'config_path',
            'checkpoint_path', 'metric_path', 'metadata_path', 'config_sha256', 'checkpoint_sha256',
            'metric_sha256', 'launch_record_path')
    record = {key: row[key] for key in keys}
    record.update(trainable_parameters=meta['trainable_parameters'], total_parameters=meta['total_parameters'],
                  metadata_sha256=sha256_file(metadata_path), launch_record_sha256=sha256_file(launch_path),
                  host_physical_memory_bytes=meta['hardware']['physical_memory_bytes'],
                  measurements=measured, origin='current' if name == 'DTAMI_C' else 'archive')
    return record


def load_protocol(reference, manifest):
    expected_counts = {'train': 949, 'validation': 193, 'test': 218}
    if {k: v['count'] for k, v in manifest['splits'].items()} != expected_counts:
        raise ValueError('The Human Activity split differs from the original PyOmniTS campaign')
    shared = {k: reference[k] for k in ('hardware', 'software', 'dependency_lock_sha256',
                                         'timing_protocol', 'peak_allocated_memory_unit')}
    # Across host boots Linux can reserve a different number of physical RAM pages.
    # Record that exact reading per run; GPU capacity, CPU, affinity and cgroup limits must match.
    shared['hardware'] = {k: v for k, v in reference['hardware'].items() if k != 'physical_memory_bytes'}
    return {**shared, 'split_sha256': manifest['split_sha256'], 'dataset_manifest_sha256': sha256_file(ROOT / MANIFEST),
            'dataset_loader_sha256': manifest['loader']['sha256'], 'dataset_raw_tree_sha256': manifest['raw']['tree_sha256'],
            'dataset_processed_tree_sha256': manifest['processed']['tree_sha256'], 'inference_samples': expected_counts['test'],
            'inference_recovered_from_cache': False, 'warmup_batches': 1}


def count_observed_targets(source, manifest):
    from sklearn.model_selection import train_test_split
    from data.dependencies.HumanActivity.HumanActivity import Activity_time_chunk, HumanActivity

    data_root = source / 'storage/datasets/HumanActivity'
    for entry in manifest['processed']['files']:
        if sha256_file(data_root / 'processed' / entry['path']) != entry['sha256']:
            raise ValueError('Processed Human Activity data differ from the training records')
    records = HumanActivity(root=str(data_root), download=False)
    _, test = train_test_split(records, train_size=0.9, random_state=42, shuffle=False)
    windows = Activity_time_chunk(test, history=3000, pred_window=300)
    if len(windows) != manifest['splits']['test']['count']:
        raise ValueError('Unexpected number of Human Activity test windows')
    return sum(int(window['y_mask'].sum()) for window in windows)


def export(training_output):
    fresh = training_output / 'source'
    bundle = table.audit.load_and_validate_bundle(ROOT / 'asoc/results')
    gate = bundle['source_transition_gate']
    if MODEL_HASH != gate['corrected_model_sha256'] or sha256_file(ROOT / 'models/DTAMI_C.py') != MODEL_HASH:
        raise ValueError('The current model differs from the guarded USHCN model')
    if sha256_file(fresh / 'models/DTAMI_C.py') != MODEL_HASH:
        raise ValueError('The fresh Human Activity source differs from the guarded USHCN model')
    paper = json.loads((ROOT / 'asoc/current_ushcn_results/forecasting.json').read_bytes())
    strict_hashes = {k: sha256_file(p) for k, p in bundle['files'].items()}
    if strict_hashes != paper['strict_bundle_sha256']:
        raise ValueError('The baseline run ledger does not match the retained benchmark')
    manifest = json.loads((ROOT / MANIFEST).read_bytes())
    protocol = load_protocol(paper['protocol'], manifest)
    archived = [r for r in bundle['final_rows'] if r['dataset'] == DATASET and r['model'] != 'DTAMI_C']
    current = [r for r in discover_runs(fresh / SOURCE_RESULTS) if r['run_kind'] == RUN_KIND]
    if (sorted((r['dataset'], r['model'], r['seed']) for r in current) != [(DATASET, 'DTAMI_C', s) for s in SEEDS]
            or len({r['launch_record_id'] for r in current}) != 1
            or {r['source_tree_sha256'] for r in current} != {gate['to_source_tree_sha256']}):
        raise ValueError('Expected exactly five fresh, guarded DTAMI-C fits in one completed campaign')

    groups = []
    jobs = {}
    for model in table.MODEL_ORDER:
        source = fresh if model == 'DTAMI_C' else ROOT
        rows = sorted((r for r in archived + current if r['model'] == model), key=lambda r: r['seed'])
        learned = model != 'LastObservation'
        if [r['seed'] for r in rows] != (SEEDS if learned else SEEDS[:1]):
            raise ValueError(f'Unexpected seeds for {model}')
        records = [checked_run(r, source, protocol) for r in rows]
        for r in records:
            if learned:
                jobs.setdefault((r['source_tree_sha256'], source), []).append((model, r))
        estimates = {k: table.audit.estimate(r['measurements'][k] for r in records)
                     if records[0]['measurements'][k] is not None else None for k in table.METRICS}
        groups.append({'model': model, 'display': table.audit.plain_model_name(model),
                       'trainable_parameters': table.audit.uniform_value(records, 'trainable_parameters', model),
                       'estimates': estimates, 'runs': records})
    snapshots = [restore_tree(tree, entries, storage=source / SOURCE_RESULTS, dataset=DATASET, context=3000, horizon=300)
                 for (tree, source), entries in sorted(jobs.items())]
    for g in groups[1:]:
        audits = [r.pop('parameter_audit') for r in g['runs']]
        if any(a != audits[0] for a in audits[1:]):
            raise ValueError(f"Different parameter inventories for {g['model']}")
        g['parameter_audit'] = audits[0]
    return {'dataset': DATASET, 'context_length': 3000, 'prediction_length': 300, 'test_series': 218,
            'test_observed_coordinates': count_observed_targets(fresh, manifest),
            'window_unit': 'milliseconds', 'batch_size': 32, 'seeds': SEEDS, 'dtami_c_beta': 0.5,
            'dtami_c_model_sha256': MODEL_HASH, 'dtami_c_source_tree_sha256': gate['to_source_tree_sha256'],
            'source': 'asoc/results/runs.csv', 'source_sha256': strict_hashes['runs.csv'],
            'strict_bundle_sha256': strict_hashes, 'source_snapshots': snapshots, 'dataset_manifest': MANIFEST.as_posix(),
            'splits': manifest['splits'],
            'protocol': protocol, 'hardware': protocol['hardware'], 'timing_protocol': protocol['timing_protocol'],
            'peak_memory_unit': 'MiB (2^20 bytes)', 'training_time_unit': 'ms per iteration',
            'inference_time_unit': 'ms per series', 'estimator': 'Arithmetic mean and sample SD across training seeds.',
            'parameter_definition': 'Sum of unique trainable model elements after strict checkpoint restoration.',
            'persistence': groups[0], 'models': groups[1:]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--training-output', type=Path, default=DEFAULT_OUTPUT, help='Directory created by train.py')
    parser.add_argument('--output-dir', type=Path, default=HERE)
    parser.add_argument('--verify', action='store_true', help='Compare raw-evidence reconstruction with both outputs')
    args = parser.parse_args()
    summary = export(args.training_output.resolve())
    groups = [summary['persistence'], *summary['models']]
    outputs = {'summary.json': json.dumps(summary, indent=2, allow_nan=False) + '\n',
               'forecasting.tex': table.render_table({'models': groups}, groups, dataset='Human Activity',
                                                    label='tab:human-activity-current')}
    if args.verify:
        for name, value in outputs.items():
            if (args.output_dir / name).read_bytes() != value.encode():
                raise ValueError(f'{name} differs from independently rebuilt measurements')
    else:
        args.output_dir.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=args.output_dir) as temporary:
            for name, value in outputs.items():
                (Path(temporary) / name).write_text(value, encoding='utf-8')
            for name in outputs:
                (Path(temporary) / name).replace(args.output_dir / name)
    for g in groups:
        print(f"{g['display']}: {g['trainable_parameters']:,} trainable parameters; MSE {g['estimates']['MSE']['mean']:.4f}")


if __name__ == '__main__':
    main()
