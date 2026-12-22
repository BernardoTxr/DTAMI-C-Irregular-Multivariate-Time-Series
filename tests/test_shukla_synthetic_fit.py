import torch
from experiments.shukla_synthetic.run import build, predict
from models.DTAMI_C_Interpolation import Model


def test_packed_matches_native_arbitrary_gaps_and_edges_and_label_invariance():
    torch.manual_seed(331)
    model = build(8).double()
    values = torch.randn(2, 8, dtype=torch.float64)
    times = torch.linspace(0, 1, 8, dtype=torch.float64)
    masks = torch.tensor([[False,True,False,True,False,False,True,False],
                          [False,False,True,False,False,True,False,False]])
    preds = predict(model, values, times, masks)
    other = values.masked_fill(~masks, float("nan"))
    torch.testing.assert_close(predict(model, other, times, masks), preds)
    for i, mask in enumerate(masks):
        for j in (~mask).nonzero().flatten().tolist():
            qt = times[j].reshape(1,1)
            sides = [mask & (times < qt.item()), mask & (times > qt.item())]
            def vx(s):
                return values[i, s].reshape(1,-1,1), times[s].reshape(1,-1)
            if all(x.any() for x in sides):
                expected = model.interpolate(*vx(sides[0]), *vx(sides[1]), qt)["pred"].reshape(())
            else:
                reverse = not sides[0].any()
                h, bound = model._boundary(*vx(sides[1] if reverse else sides[0]), None,
                                           reverse=bool(reverse))
                expected = model.output_projection(model.time_translation(h, qt[:,0]-bound)).reshape(())
            torch.testing.assert_close(preds[i,j], expected, atol=1e-10, rtol=1e-10)
    preds[~masks].square().mean().backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())
