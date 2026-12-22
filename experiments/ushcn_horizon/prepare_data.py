"""Verify native USHCN batches and export the fixed-origin test targets and coverage."""

import argparse
from copy import copy
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import torch
import yaml

from horizon_data import ROOT, CUTOFF, TIME_SCALE, HORIZONS, horizon_loader
from asoc.dataset_manifest import canonical_json_bytes, split_manifest
from data.data_provider.data_factory import data_provider

HERE = Path(__file__).resolve().parent
DATA = ROOT / 'storage/datasets/USHCN'
MANIFEST = ROOT / 'storage/asoc_dataset_manifests/USHCN.json'
CONFIGS = {
    'collate_fn': 'configs/DTAMI_C/DTAMI_C_asoc_final_20261029T023924459538Z_seed2024/USHCN.yaml',
    'collate_fn_patch': 'configs/tPatchGNN/tPatchGNN_asoc_final_20261028T063208915882Z_seed2024/USHCN.yaml',
}


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def percentiles(values):
    keys = ('min', 'p25', 'median', 'p75', 'max')
    return dict(zip(keys, np.quantile(values, [0, .25, .5, .75, 1]).round(5).tolist()))


def coverage(arrays, start, stop):
    m = arrays['y_mask'][:, start:stop]
    elapsed = arrays['time'].astype(np.float64)[:, start:stop] - CUTOFF
    return {'stations': len(m), 'query_timestamps': int(m.any(axis=2).sum()),
            'observed_entries': int(m.sum()),
            'observed_entries_by_channel': m.sum(axis=(0, 1)).tolist(),
            'elapsed_from_cutoff': percentiles(elapsed), 'elapsed_at_last_rank': percentiles(elapsed[:, -1])}


def prepare():
    frozen = json.loads(MANIFEST.read_text())
    campaign = json.loads((ROOT / 'asoc/real_data_campaign.json').read_text())
    split = split_manifest('USHCN', DATA, campaign['datasets']['USHCN'])
    if split['split_sha256'] != frozen['split_sha256'] or split['splits'] != frozen['splits']:
        raise ValueError('Split membership differs from the original experiment')
    for group in ('raw', 'processed'):
        for entry in frozen[group]['files']:
            if digest(DATA / group / entry['path']) != entry['sha256']:
                raise ValueError(f'{group} file differs from the original experiment')
    frame = pd.read_parquet(DATA / 'processed/USHCN_DeBrouwer2019.parquet')
    archives = []
    checks = {}
    for collator, name in CONFIGS.items():
        cfg = SimpleNamespace(**yaml.safe_load((ROOT / name).read_text()))
        cfg.num_workers = 0
        cfg.dataset_root_path = str(DATA)
        ds, extended = horizon_loader(cfg, 24)
        _, short = data_provider(copy(cfg), 'test')
        rows = [frame.loc[station] for station in ds.station_ids]
        histories = [row.loc[row.index <= CUTOFF] for row in rows]
        futures = [row.loc[row.index > CUTOFF] for row in rows]
        time = np.stack([f.index[:24].to_numpy(dtype=np.float32) for f in futures])
        vals = np.stack([f.iloc[:24].to_numpy(dtype=np.float32) for f in futures])
        if time.shape != (112, 24) or not np.isfinite(vals).any(axis=-1).all():
            raise AssertionError('Expected 24 actual nonempty future events at each of 112 stations')
        for index, hist in enumerate(histories):
            src = ds.native[index]
            np.testing.assert_array_equal(src['x_mark'].numpy(), hist.index.to_numpy(dtype=np.float32) / TIME_SCALE)
            np.testing.assert_equal(src['x'].numpy(), hist.to_numpy(dtype=np.float32))
        sample_ids = []
        offset = 0
        n_entries = 0
        omitted = []
        for original, longer in zip(short, extended, strict=True):
            size = len(longer['station_id'])
            ix = slice(offset, offset + size)
            for k in ('x', 'x_mark', 'x_mask', 'sample_ID'):
                torch.testing.assert_close(longer[k], original[k], atol=0, rtol=0)
            np.testing.assert_array_equal(longer['station_id'].numpy(), ds.station_ids[ix])
            np.testing.assert_array_equal(longer['y_mark'][:, :, 0].numpy(), time[ix] / TIME_SCALE)
            np.testing.assert_array_equal(longer['y'].numpy(), np.nan_to_num(vals[ix]))
            np.testing.assert_array_equal(longer['y_mask'].numpy(), np.isfinite(vals[ix]))
            for row in range(size):
                active = original['y_mask'][row].bool().any(dim=-1)
                eligible = torch.ones(3, dtype=torch.bool)
                if collator == 'collate_fn_patch':
                    # The original time-binned target patch ends at 160, even if a
                    # station's second or third event occurs later.
                    edge = (cfg.seq_len + cfg.patch_len) / TIME_SCALE
                    eligible = longer['y_mark'][row, :3, 0] < edge
                for rank in torch.where(~eligible)[0].tolist():
                    omitted.append({'station_id': ds.station_ids[offset + row], 'rank': rank + 1,
                                    'time': round(float(time[offset + row, rank]), 4),
                                    'observed_entries': int(longer['y_mask'][row, rank].sum())})
                for k in ('y', 'y_mark', 'y_mask'):
                    torch.testing.assert_close(original[k][row, active], longer[k][row, :3][eligible], atol=0, rtol=0)
            n_entries += int(original['y_mask'].sum())
            sample_ids.extend(longer['sample_ID'].long().tolist())
            offset += size
        if hashlib.sha256(canonical_json_bytes(sample_ids)).hexdigest() != frozen['splits']['test']['identities_sha256']:
            raise AssertionError('Native loader test row labels differ from the original experiment')
        if offset != len(ds) or len(set(sample_ids)) != offset or len(set(ds.station_ids)) != offset:
            raise AssertionError('Repeated or missing station rows')
        checks[collator] = {'exact_context_and_native_target_rows': True, 'native_scalar_entries': n_entries,
                            'common_grid_h3_events_omitted_by_native_collator': omitted,
                            'native_held_out_rows': offset, 'native_context_slots': int(original['x'].shape[1]),
                            'native_target_slots_including_padding': int(original['y'].shape[1]),
                            'reference_config': name, 'config_sha256': digest(ROOT / name)}
        archives.append(dict(station_id=np.array(ds.station_ids), native_sample_id=np.array(sample_ids),
                             time=time, y=np.nan_to_num(vals), y_mask=np.isfinite(vals),
                             n_context=np.array(list(map(len, histories))), n_future_available=np.array(list(map(len, futures)))))
    a, b = archives
    for k in a:
        np.testing.assert_array_equal(a[k], b[k])
    report = {'dataset': 'USHCN', 'context_cutoff': CUTOFF, 'model_time_divisor': TIME_SCALE,
              'units': 'rounded benchmark time units from the processed USHCN release',
              'channels': frame.columns.tolist(), 'ordered_station_ids': a['station_id'].tolist(),
              'split_counts': {k: v['count'] for k, v in frozen['splits'].items()},
              'stations_with_empty_context': a['station_id'][a['n_context']==0].tolist(),
              'post_cutoff_event_distribution': percentiles(a['n_future_available']),
              'cumulative': {str(h): coverage(a, 0, h) for h in HORIZONS},
              'bands': {f'{i+1}-{j}': coverage(a, i, j) for i, j in zip((0,3,6,12), HORIZONS)},
              'verification': checks,
              'source': {'frozen_manifest': str(MANIFEST.relative_to(ROOT)), 'manifest_sha256': digest(MANIFEST),
                         'split_sha256': frozen['split_sha256'], 'raw': frozen['raw']['files'],
                         'processed': frozen['processed']['files']}}
    return a, report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--verify', action='store_true', help='reconstruct and compare the archived outputs')
    parser.add_argument('--output', type=Path, default=HERE / 'results')
    args = parser.parse_args()
    arrays, report = prepare()
    npz, js = args.output / 'test_targets.npz', args.output / 'coverage.json'
    if args.verify:
        with np.load(npz, allow_pickle=False) as saved:
            if sorted(saved.files) != sorted(arrays):
                raise AssertionError('Target archive fields differ')
            for k in arrays:
                np.testing.assert_array_equal(arrays[k], saved[k])
        report['source']['target_archive_sha256'] = digest(npz)
        if report != json.loads(js.read_text()):
            raise AssertionError('Coverage report differs')
    else:
        args.output.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(npz, **arrays)
        report['source']['target_archive_sha256'] = digest(npz)
        js.write_text(json.dumps(report, indent=2, allow_nan=False) + '\n')
    print('Verified 112 stations, native context and all original target entries for both collators.')
    print({h: block['observed_entries'] for h, block in report['cumulative'].items()})


if __name__ == '__main__':
    main()
