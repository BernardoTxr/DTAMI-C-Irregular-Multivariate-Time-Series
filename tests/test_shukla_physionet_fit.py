from copy import deepcopy

import pytest
import torch

from experiments.shukla_physionet.run import build, predict


@pytest.mark.parametrize("device",["cpu"]+ (["cuda"] if torch.cuda.is_available() else []))
def test_directional_cache_matches_native_and_never_ingests_hidden_values(device):
    torch.manual_seed(7)
    model = build(8,channels=3).to(device)
    model.train()
    values = torch.randn(4,8,3,device=device)
    mask = torch.tensor([[False,True,False,True,False,False,True,False],
                         [False,False,True,False,False,False,False,False],
                         [False]*8,
                         [True,False,False,False,False,False,False,True]],device=device)
    measured = torch.rand(values.shape,device=device)>.35
    measured[:,:,0]=True
    times = (torch.arange(8,device=device)*.125).expand(4,-1)
    query = torch.tensor([[0,2,4,7],[0,1,3,7],[1,2,3,4],[1,2,3,6]],device=device)
    pred=predict(model,values,measured,times,mask,query)
    clean=values.masked_fill(~(mask[...,None]&measured),float("nan"))
    torch.testing.assert_close(predict(model,clean,measured,times,mask,query),pred)
    reference = deepcopy(model)
    outputs = []
    for i in range(len(values)):
        row = []
        for j in query[i]:
            left = mask[i] & (times[i]<times[i,j])
            right = mask[i] & (times[i]>times[i,j])
            if left.any() and right.any():
                result = reference.interpolate(values[i:i+1,left],times[i:i+1,left],values[i:i+1,right],
                         times[i:i+1,right],times[i:i+1,j:j+1],measured[i:i+1,left],measured[i:i+1,right])["pred"]
                row.append(result[0,0])
            elif left.any() or right.any():
                reverse = not bool(left.any())
                side = right if reverse else left
                h,t = reference._boundary(values[i:i+1,side],times[i:i+1,side],
                                          measured[i:i+1,side],reverse=reverse)
                row.append(reference.output_projection(reference.time_translation(h,times[i,j:j+1]-t))[0])
            else:
                row.append(reference.output_projection.bias)
        outputs.append(torch.stack(row))
    expected = torch.stack(outputs)
    torch.testing.assert_close(pred,expected,rtol=3e-5,atol=2e-6)
    pred.sum().backward()
    expected.sum().backward()
    for a,b in zip(model.parameters(),reference.parameters(),strict=True):
        torch.testing.assert_close(a.grad,b.grad,rtol=1e-4,atol=1e-5)
