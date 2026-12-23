"""Label held-out Human Activity target readings for the spike comparison.

The history label requires a complete spike and return before the forecast.
Target spike labels use observed neighboring values retrospectively for scoring.
Predictions are never consulted by either label.
"""
import argparse
import hashlib
import json
from pathlib import Path
from tempfile import NamedTemporaryFile

import torch

from diagnostic_excursions import isolated_spike_indices
from diagnostic_export import OUTPUT


def labels(window, history_cutoffs, target_cutoffs):
    n = len(window['targets'])
    after_spike = [False] * n
    last_spike_age = [None] * n
    target_is_spike = [None] * n
    large_change = [False] * n
    flagged_history = 0
    for channel, cutoff in enumerate(history_cutoffs):
        past = [(t, v) for t, c, v in window['context'] if c == channel]
        future = [(i, v) for i, (_, c, v) in enumerate(window['targets']) if c == channel]
        history_values = torch.tensor([v for _, v in past], dtype=torch.float32)
        spike_indices = isolated_spike_indices(history_values, cutoff).tolist()
        flagged_history += len(spike_indices)
        if not future:
            continue
        if not past:
            raise ValueError(f"No channel {channel} history for window {window['id']}")
        age = -past[spike_indices[-1]][0] if spike_indices else None
        values = torch.cat((history_values, torch.tensor([v for _, v in future], dtype=torch.float32)))
        all_spikes = set(isolated_spike_indices(values, cutoff).tolist())
        for j, (i, v) in enumerate(future):
            k = len(past) + j
            after_spike[i] = bool(spike_indices)
            last_spike_age[i] = age
            large_change[i] = abs(v - past[-1][1]) > target_cutoffs[channel]
            if 0 < k < len(values) - 1:
                target_is_spike[i] = k in all_spikes
    return dict(id=window['id'], spike_in_channel_history=after_spike,
                last_spike_age_ms=last_spike_age, large_target_change=large_change,
                target_is_spike=target_is_spike), flagged_history


def run(directory):
    source = directory / 'forecast.json'
    payload = source.read_bytes()
    forecast = json.loads(payload)
    previous = json.loads((directory / 'excursion_sensitivity.json').read_text())['counts']['0.95']
    displacement = json.loads((directory / 'displacement.json').read_text())
    windows = []
    n_history_spikes = n_windows_with_spikes = 0
    for window in forecast['windows']:
        flags, count = labels(window, previous['channel_thresholds'], displacement['channel_thresholds'])
        windows.append(flags)
        n_history_spikes += count
        n_windows_with_spikes += count > 0
    n_targets = sum(len(w['target_is_spike']) for w in windows)
    n_after_spike = sum(sum(w['spike_in_channel_history']) for w in windows)
    n_large = sum(sum(w['large_target_change']) for w in windows)
    evaluable = [v for w in windows for v in w['target_is_spike'] if v is not None]
    assert n_targets == forecast['metadata']['observed_targets']
    assert n_history_spikes == previous['changed_context_coordinates']
    assert n_windows_with_spikes == previous['changed_windows']
    assert n_large == displacement['group_scores']['large']['n']
    return dict(forecast_sha256=hashlib.sha256(payload).hexdigest(),
                test_split_sha256=forecast['metadata']['test_split_sha256'],
                history_step_cutoffs=previous['channel_thresholds'],
                forecast_change_cutoffs=displacement['channel_thresholds'],
                description='One flag per forecast.json target in identical window and target order. '
                'History flags refer to any completed same-channel spike during the three-second input. '
                'Age is measured from the flagged middle reading to the cutoff. '
                'Target spike labels score the middle of a same-channel triple retrospectively, '
                'and are null when an adjacent reading is unavailable within the window.',
                counts=dict(windows=len(windows), targets=n_targets, history_spikes=n_history_spikes,
                            windows_with_history_spike=n_windows_with_spikes, targets_after_history_spike=n_after_spike,
                            large_target_changes=n_large, targets_evaluable_for_spike=len(evaluable),
                            spikes_among_evaluable_targets=sum(evaluable)), windows=windows)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--diagnostics', type=Path, default=OUTPUT.parent)
    args = parser.parse_args()
    result = run(args.diagnostics)
    output = args.diagnostics / 'spike_target_flags.json'
    with NamedTemporaryFile('w', dir=args.diagnostics, delete=False) as handle:
        json.dump(result, handle, separators=(',', ':'), allow_nan=False)
        temporary = Path(handle.name)
    temporary.replace(output)
    print(json.dumps(result['counts']))
