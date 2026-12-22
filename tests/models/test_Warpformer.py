from types import SimpleNamespace

import torch

from layers.Warpformer.WarpingLayer import Almtx


def test_alignment_matrix_uses_exact_requested_length():
    torch.manual_seed(11)
    layer = Almtx(SimpleNamespace(d_model=64), 98)
    hidden = torch.randn(1, 12, 19, 64)
    mask = torch.ones(1, 12, 19)

    bound_mask, weights = layer(hidden, mask)

    assert bound_mask.shape == (12, 98, 19)
    assert weights.shape == (12, 98, 19)
    assert torch.isfinite(weights).all()
