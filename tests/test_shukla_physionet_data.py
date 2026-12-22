"""Parity of the archive and timestamp selections with the pinned HeTVAE release."""
from contextlib import chdir
import importlib.util
from pathlib import Path

import numpy as np
import pytest
import torch

from experiments.shukla_physionet.data import DATA_PATH, DIM, array_digest, load_cohort


@pytest.fixture(scope="module")
def released():
    src = DATA_PATH.parents[1] / "src"
    if not (src / "utils.py").is_file() or not DATA_PATH.is_file():
        pytest.skip("Install the official HeTVAE checkout in storage/source_snapshots/hetvae")
    spec = importlib.util.spec_from_file_location("hetvae_physionet_original", src / "utils.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    with chdir(src):
        loaders = mod.get_physionet_data(batch_size=128)
    old_threads = torch.get_num_threads()
    torch.set_num_threads(2)
    try:
        yield load_cohort(), mod, loaders
    finally:
        torch.set_num_threads(old_threads)


def test_all_archived_splits_and_fixed_masks(released):
    cohort, source, loaders = released
    for split, key in (("train", "train"), ("validation", "val"), ("test", "test")):
        loader = loaders[key+"_dataloader"]
        data = cohort.splits[split]
        assert torch.equal(torch.as_tensor(loader.dataset), data)
        if split == "train":
            continue
        fixed = cohort.eval_masks(split)
        pos = 0
        for batch in loader:
            orig = batch[:, :, DIM:2*DIM]
            end = pos + len(batch)
            native = source.subsample_timepoints(orig.clone(), .5, shuffle=False).bool()
            observed = orig.bool() & fixed[pos:end, :, None]
            assert torch.equal(observed, native)
            pos = end
        assert pos == len(data)

    train = cohort.splits["train"]
    val = cohort.validation_indices
    fit = cohort.selection_indices
    assert len(torch.unique(torch.cat((val,fit)))) == len(val) + len(fit) == len(train)
    assert torch.equal(train[val], cohort.splits["validation"])
    assert torch.equal(fit, fit.sort().values)


def test_test_denominator_edges_and_table1_mean_row(released):
    cohort, _, _ = released
    x = cohort.splits["test"]
    measured = x[:,:,DIM:2*DIM].bool()
    rows = cohort.eval_masks("test")
    visible = rows[:,:,None] & measured
    target = measured & ~visible
    assert rows.any(dim=1).all()
    assert not (visible & target).any()
    assert torch.equal(target | visible, measured)
    assert int(visible.sum()) == 347444
    assert int(target.sum()) == 351694
    assert int(target.any(dim=-1).sum()) == 60348
    assert array_digest(target) == "ba332bb446fab9e151c3f6855ea3ad1d600939e10ce021b54235f2b441511897"
    # Table 1's mean row provides a diagnostic independent of the authors' source code.
    train = cohort.splits["train"]
    means = train[:,:,:DIM].sum(dim=(0,1), dtype=torch.float64) / train[:,:,DIM:2*DIM].sum(dim=(0,1))
    err = (x[:,:,:DIM] - means)[target]
    assert round(float(err.abs().mean()),4) == .7396
    assert round(float(err.square().mean()),4) == 1.1634


def test_native_training_rng_and_empty_context(released):
    cohort, source, loader = released
    net_rng_seed = 1
    loader_train = loader["train_dataloader"]
    saved_rng = np.random.get_state()
    try:
        np.random.seed(net_rng_seed)
        for epoch in (1,2,11):
            if epoch == 11:
                # The last evaluation batch after epoch 10 resets global NumPy state.
                native = torch.as_tensor(loader["test_dataloader"].dataset[-5:])[:,:,DIM:2*DIM]
                source.subsample_timepoints(native.clone(),.5,shuffle=False)
            selected = cohort.train_masks(epoch,seed=net_rng_seed)
            pos=0
            for batch in loader_train:
                native=source.subsample_timepoints(batch[:,:,DIM:2*DIM].clone(),.5,shuffle=True)
                end=pos+len(batch)
                assert torch.equal(native.any(dim=2),selected[pos:end])
                pos=end
            assert pos==6400
            assert int((~selected.any(dim=1)).sum())==10
        assert torch.equal(cohort.train_masks(11,seed=net_rng_seed),cohort.train_masks(21,seed=net_rng_seed))
    finally:
        np.random.set_state(saved_rng)
