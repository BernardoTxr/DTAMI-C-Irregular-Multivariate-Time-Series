"""Restore the selected checkpoints against one verified source snapshot in isolation."""

import importlib
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import torch
import yaml


def restore(run):
    cfg = SimpleNamespace(**yaml.safe_load(Path(run['config']).read_text()))
    if (cfg.seed, cfg.model_name, cfg.dataset_name, cfg.seq_len, cfg.pred_len) != (
            run['seed'], run['model'], run['dataset'], run['context'], run['horizon']):
        raise ValueError(f'Unexpected model configuration in {run["config"]}')
    # Latent ODE also constructs its Gaussian prior on this device. Placement
    # is immaterial to parameter counting and permits this audit on CPU.
    cfg.gpu_id = 'cpu'
    module = importlib.import_module('models.' + cfg.model_name)
    net = module.Model(cfg).cpu()
    state = torch.load(run['checkpoint'], map_location='cpu', weights_only=True)
    net.load_state_dict(state, strict=True)
    if any(not torch.equal(value.cpu(), state[key]) for key, value in net.state_dict().items()):
        raise ValueError(f'Checkpoint tensors differ after strict restoration for {run["model"]}')

    groups = {}
    for key, parameter in net.named_parameters(remove_duplicate=False):
        groups.setdefault(id(parameter), []).append(key)
    unique = list(net.parameters())
    if len(groups) != len(unique):
        raise ValueError('Named and unnamed parameter inventories differ')
    audit = {'trainable_parameters': sum(p.numel() for p in unique if p.requires_grad),
             'registered_parameters': sum(p.numel() for p in unique),
             'registered_buffer_elements': sum(b.numel() for b in net.buffers()),
             'unique_parameter_tensors': len(unique),
             'parameter_aliases': [names for names in groups.values() if len(names) > 1],
             'trainable_complex_elements': sum(p.numel() for p in unique if p.requires_grad and p.is_complex())}
    if len({p.untyped_storage().data_ptr() for p in unique if p.numel()}) != sum(bool(p.numel()) for p in unique):
        raise ValueError('Distinct parameters share underlying storage; an explicit count is required')
    return audit


if __name__ == '__main__':
    sys.path.insert(0, str(Path.cwd()))
    request = json.loads(Path(sys.argv[1]).read_text())
    results = [restore(r) for r in request]
    Path(sys.argv[2]).write_text(json.dumps(results, allow_nan=False))
