"""Rebuild the USHCN accuracy and efficiency panel from the 40 paper-matched runs."""

import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tarfile
import tempfile

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))
from asoc.aggregate_results import sha256_file, sha256_file_set
from asoc.generate_publication_artifacts import estimate

PAPER = ROOT / 'asoc/current_ushcn_results/forecasting.json'
RESULTS = ROOT / 'asoc/results'
STORAGE = ROOT / 'storage/results'
SNAPSHOTS = ROOT / 'storage/source_snapshots'
ACCURACY = ('MSE', 'MAE')
MEMORY = ('training_peak_allocated_memory', 'inference_peak_allocated_memory')
TIMES = ('training_ms_per_iteration', 'inference_ms_per_sample')


def load_run(group, entry, rows, paper):
    name, seed = group['model'], entry['seed']
    matches = [r for r in rows if r['dataset'] == 'USHCN' and r['model'] == name and r['seed'] == str(seed)
               and r['launch_record_id'] == entry['launch_record_id'] and r['config_sha256'] == entry['config_sha256']]
    if len(matches) != 1:
        raise ValueError(f'Expected exactly one run for {name}, seed {seed}')
    row = matches[0]
    if any(row[k] != entry[k] for k in ('campaign','run_kind','source_tree_sha256','checkpoint_sha256','metric_sha256')):
        raise ValueError(f'Run provenance mismatch for {name}, seed {seed}')
    if name == 'DTAMI_C' and (float(row['beta']) != .5 or row['run_kind'] != 'final_reliability_beta_0p5'
                              or row['source_tree_sha256'] != paper['dtami_c_source_tree_sha256']):
        raise ValueError('DTAMI-C must come from the guarded beta=0.5 cohort')
    config, checkpoint, metric, metadata = [STORAGE / row[k + '_path'] for k in ('config','checkpoint','metric','metadata')]
    if (sha256_file(config) != entry['config_sha256']
            or sha256_file_set([checkpoint], relative_to=config.parent) != entry['checkpoint_sha256']
            or sha256_file_set([metric], relative_to=config.parent) != entry['metric_sha256']):
        raise ValueError(f'Measurement, weight or configuration file differs for {name}, seed {seed}')
    provenance = json.loads(metadata.read_text())
    for key in ('source_tree_sha256','config_sha256','dataset_manifest_sha256','split_sha256','dependency_lock_sha256'):
        if provenance[key] != row[key]:
            raise ValueError(f'Run metadata disagrees with ledger on {key}')
    for key in ('dataset_manifest_sha256','split_sha256','dependency_lock_sha256','hardware','software',
                'timing_protocol','peak_allocated_memory_unit','inference_samples'):
        if provenance[key] != paper['protocol'][key]:
            raise ValueError(f'Run metadata disagrees with benchmark protocol on {key}')
    if provenance['seed'] != seed or provenance['run_status'] != 'complete' or not provenance['checkpoint_reload']['strict']:
        raise ValueError(f'Invalid measurement metadata for {name}, seed {seed}')
    scores = json.loads(metric.read_text())
    measured = {k: scores[k] for k in ACCURACY} | {k: provenance[k] for k in MEMORY + TIMES}
    for k, v in measured.items():
        if float(row[k]) != v:
            raise ValueError(f'Ledger and measured {k} differ for {name}, seed {seed}')
    run = {**entry, 'config_path': row['config_path'], 'checkpoint_path': row['checkpoint_path'],
           'metric_path': row['metric_path'], 'metadata_path': row['metadata_path'], 'metadata_sha256': sha256_file(metadata),
           'trainable_parameters': provenance['trainable_parameters'], 'total_parameters': provenance['total_parameters'],
           'measurements': {k: v / 2**20 if k in MEMORY else v for k, v in measured.items()}}
    for k in ('trainable_parameters', 'total_parameters'):
        if run[k] != int(row[k]):
            raise ValueError(f'Ledger and run metadata differ on {k} for {name}, seed {seed}')
    return run


def restore_tree(tree, jobs, *, storage=STORAGE, dataset='USHCN', context=150, horizon=3):
    path, = SNAPSHOTS.glob(f'*{tree[:8]}*.tar.gz')
    with tempfile.TemporaryDirectory() as work:
        work = Path(work)
        with tarfile.open(path) as archive:
            fingerprint = hashlib.sha256()
            for member in sorted(archive.getmembers(), key=lambda entry: entry.name):
                if not member.isfile():
                    raise ValueError(f'Unexpected nonfile member of snapshot: {member.name}')
                file_hash = hashlib.sha256(archive.extractfile(member).read()).digest()
                fingerprint.update(member.name.encode() + b'\0' + file_hash + b'\n')
            if fingerprint.hexdigest() != tree:
                raise ValueError(f'Byte fingerprint mismatch in snapshot {path.name}')
            archive.extractall(work, filter='data')
        request = [{'model': name, 'seed': run['seed'], 'dataset': dataset, 'context': context, 'horizon': horizon,
                    'config': str(storage / run['config_path']),
                    'checkpoint': str(storage / run['checkpoint_path'])} for name, run in jobs]
        (work / 'request.json').write_text(json.dumps(request))
        env = dict(os.environ, PYTHONDONTWRITEBYTECODE='1', PYOMNITS_LOG_DIR=str(work / 'logs'),
                   CUDA_VISIBLE_DEVICES='', OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1')
        subprocess.run([sys.executable, str(HERE / 'restore.py'), 'request.json', 'response.json'],
                       cwd=work, env=env, check=True)
        audits = json.loads((work / 'response.json').read_text())
        for (name, run), audit in zip(jobs, audits, strict=True):
            if (audit['trainable_parameters'] != run['trainable_parameters']
                    or audit['registered_parameters'] != run['total_parameters']):
                raise ValueError(f'Native parameter inventory disagrees with training record for {name}, seed {run["seed"]}')
            run['parameter_audit'] = audit
    return {'path': str(path.relative_to(ROOT)), 'archive_sha256': sha256_file(path), 'source_tree_sha256': tree}


def export():
    paper = json.loads(PAPER.read_text())
    for name, expected in paper['strict_bundle_sha256'].items():
        if sha256_file(RESULTS / name) != expected:
            raise ValueError(f'Original forecasting bundle changed: {name}')
    with (RESULTS / 'runs.csv').open() as stream:
        rows = list(csv.DictReader(stream))
    jobs = {}
    groups = []
    for group in paper['models']:
        if group['model'] == 'LastObservation':
            continue
        records = [load_run(group, entry, rows, paper) for entry in group['runs']]
        if [r['seed'] for r in records] != list(range(2024,2029)):
            raise ValueError(f'Expected five distinct model seeds for {group["model"]}')
        estimates = {k: estimate(r['measurements'][k] for r in records) for k in ACCURACY + MEMORY + TIMES}
        if estimates != group['estimates']:
            raise ValueError(f'Reaggregated metrics disagree with forecasting table for {group["model"]}')
        for r in records:
            jobs.setdefault(r['source_tree_sha256'], []).append((group['model'], r))
        groups.append({'model': group['model'], 'display': group['display'], 'estimates': estimates, 'runs': records})
    if len({g['model'] for g in groups}) != 8:
        raise ValueError('Expected the eight learned forecasting methods')
    snapshots = [restore_tree(tree, jobs[tree]) for tree in sorted(jobs)]
    for group in groups:
        audits = [r.pop('parameter_audit') for r in group['runs']]
        if not all(audit == audits[0] for audit in audits):
            raise ValueError(f'Nonuniform architecture across seeds for {group["model"]}')
        group.update(parameter_audit=audits[0], trainable_parameters=audits[0]['trainable_parameters'])
    return {'dataset': 'USHCN', 'context_length': 150, 'prediction_length': 3, 'test_series': 112,
            'source': str(PAPER.relative_to(ROOT)), 'source_sha256': sha256_file(PAPER),
            'strict_bundle_sha256': paper['strict_bundle_sha256'], 'source_snapshots': snapshots,
            'hardware': paper['protocol']['hardware'], 'timing_protocol': paper['protocol']['timing_protocol'],
            'peak_memory_unit': 'MiB (2^20 bytes)', 'training_time_unit': 'ms per iteration',
            'inference_time_unit': 'ms per series', 'seeds': list(range(2024,2029)),
            'estimator': 'Arithmetic mean and sample SD over the five archived training seeds.',
            'parameter_definition': 'Sum of numel for unique model parameters with requires_grad=True after strict native checkpoint restoration. Buffers excluded; shared parameters counted once.',
            'models': groups}


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--verify', action='store_true', help='reconstruct and compare the archived summary')
    parser.add_argument('--output', type=Path, default=HERE / 'summary.json')
    args = parser.parse_args()
    result = export()
    if args.verify:
        if result != json.loads(args.output.read_text()):
            raise ValueError('Stored efficiency summary differs from reconstructed results')
    else:
        temporary = args.output.with_suffix('.json.tmp')
        temporary.write_text(json.dumps(result, indent=2, allow_nan=False) + '\n')
        temporary.replace(args.output)
    for group in result['models']:
        print(f'{group["display"]}: {group["trainable_parameters"]:,} trainable parameters')
