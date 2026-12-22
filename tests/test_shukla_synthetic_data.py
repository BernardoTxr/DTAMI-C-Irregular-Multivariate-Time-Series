"""Generator and mask checks against both the equations and the upstream release."""
import ast
import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from experiments.shukla_synthetic.data import BATCH_SIZES, load_cohort


UPSTREAM = Path(__file__).resolve().parents[1] / "storage/source_snapshots/hetvae/src"


def test_paper_equations_sampling_and_disjoint_splits():
    cohort = load_cohort()
    n, t = cohort.values.shape
    assert (n, t) == (2000, 50)
    rng = np.random.RandomState(0)
    z = rng.normal(size=10)
    times = np.arange(1, 51) * .02
    refs = np.arange(1, 11) * .1
    expected = []
    for time in times:
        w = np.exp(-120 * (time - refs) ** 2)
        expected.append(np.dot(w, z) / np.sum(w))
    expected = np.array(expected)
    np.testing.assert_array_equal(cohort.times.numpy(), times.astype("float32"))
    np.testing.assert_allclose(cohort.clean[0], expected, atol=1e-7)
    np.testing.assert_allclose(cohort.values[0], expected + rng.normal(0, .1, t), atol=1e-7)
    assert cohort.values.min() < 0 and cohort.values.max() > 1
    context = cohort.eval_masks("test", mode="sparse")
    assert set(context.sum(1).tolist()) == set(range(3, 11))
    assert torch.equal(context, cohort.eval_masks("test", mode="sparse"))
    first, second = cohort.train_masks(1), cohort.train_masks(2)
    assert not torch.equal(first, second)
    assert torch.equal(cohort.train_masks(2), second)
    shrunk = load_cohort(disjoint_validation=True)
    split = {k:set(v.tolist()) for k,v in shrunk.splits.items()}
    assert len(split["train"]) == 1280 and len(split["validation"]) == 320 and len(split["test"]) == 400
    assert len(split["train"] | split["validation"] | split["test"]) == 2000
    assert torch.equal(shrunk.splits["test"], cohort.splits["test"])
    assert torch.equal(shrunk.values, cohort.values)


@pytest.fixture
def native():
    if not (UPSTREAM / "utils.py").exists():
        pytest.skip("pinned reml-lab/hetvae checkout required for upstream parity")
    spec = importlib.util.spec_from_file_location("reference_hetvae_utils", UPSTREAM / "utils.py")
    utils = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(utils)
    loaders = utils.get_synthetic_data(SimpleNamespace(n=2000,batch_size=128))
    return utils, loaders, np.random.get_state()


def test_upstream_values_splits_and_evaluation_batches(native):
    utils, obj, _ = native
    cohort = load_cohort("upstream")
    for split, native_split in (("train","train_dataloader"),("validation","val_dataloader"),("test","test_dataloader")):
        x = obj[native_split].dataset
        assert torch.equal(x[:,:,0], cohort.values[cohort.splits[split]])
        assert torch.equal(x[:,:,2], cohort.times.expand(len(x),-1))
        actual = cohort.eval_masks(split, mode="half")
        expected = [utils.subsample_timepoints(batch[:,:,1:2].clone(), .5, shuffle=False).bool().squeeze(-1)
                    for batch in obj[native_split]]
        assert torch.equal(actual, torch.cat(expected))
    assert torch.equal(cohort.clean[cohort.splits["test"]], torch.from_numpy(obj["ground_truth"]).float())


def test_native_training_sampler_and_evaluation_rng_reset(native):
    utils, obj, state = native
    cohort = load_cohort("upstream")
    tree = ast.parse((UPSTREAM / "train.py").read_text())
    branch = next(node for node in ast.walk(tree) if isinstance(node, ast.If)
                  and "args.dataset == 'toy'" == ast.unparse(node.test) and node.body
                  and any(isinstance(c, ast.Name) and c.id == "subsampled_mask" for c in ast.walk(node.body[0])))
    sampler = compile(ast.Module(body=branch.body, type_ignores=[]), "<upstream_toy_training_mask>", "exec")
    np.random.set_state(state)
    for epoch in (1, 2, 101, 102):
        if epoch == 101:
            last_batch = obj["test_dataloader"].dataset[-BATCH_SIZES["test"]:]
            utils.subsample_timepoints(last_batch[:,:,1:2].clone(), .5, shuffle=False)
        found = []
        for batch in obj["train_dataloader"]:
            scope = dict(torch=torch,np=np,dim=1,device="cpu",train_batch=batch,batch_len=len(batch))
            exec(sampler,scope)
            found.append(scope["subsampled_mask"].squeeze(-1).bool())
        assert torch.equal(cohort.train_masks(epoch), torch.cat(found))


def test_notebook_first_twenty_test_display_masks(native):
    cohort = load_cohort("upstream")
    _, obj, _ = native
    notebook = json.loads((UPSTREAM / "synthetic_data_interpolation.ipynb").read_text())
    source = next("".join(c["source"]) for c in notebook["cells"] if "def viz(" in "".join(c["source"]))
    tree = ast.parse(source)
    loop = next(n for n in ast.walk(tree) if isinstance(n,ast.For) and ast.unparse(n.target)=="i")
    sampler = compile(ast.Module(body=[loop],type_ignores=[]), "<upstream_plot_training_mask>", "exec")
    np.random.seed(0)
    for count in (3,10,20):
        expected = []
        for batch in list(obj["test_dataloader"])[:4]:
            mask = torch.zeros_like(batch[:,:,1:2])
            exec(sampler,dict(np=np,low=count,seqlen=batch.size(1),batch_len=len(batch),subsampled_mask=mask))
            expected.append(mask.squeeze(-1).bool())
        assert torch.equal(cohort.eval_masks("test", mode=count)[:20],torch.cat(expected))
