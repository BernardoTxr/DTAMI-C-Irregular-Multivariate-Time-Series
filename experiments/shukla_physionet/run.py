"""Fresh DTAMI-C fits on the released HeTVAE PhysioNet tensors and masks."""
import argparse
import fcntl
import hashlib
import json
import os
import platform
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from torch.nn import functional as F
from models.DTAMI_C_Interpolation import Model

ROOT = Path(__file__).resolve().parents[2]
SEEDS = (1, 2, 3, 4, 5)
CHANNELS = 41
DEFAULTS = dict(width=64, batch_size=128, lr=.001, patience=10, max_epochs=300)
OUT = ROOT / "storage/shukla_physionet/full"


def build(width, channels=CHANNELS):
    return Model(SimpleNamespace(task_name="interpolation", enc_in=channels, d_model=width,
                                 pred_len_max_irr=None, pred_len=1, dtami_c_beta=.5))


def _indices(active):
    """Row indices in increasing order and padding validity, including empty contexts."""
    positions = torch.arange(active.shape[1], device=active.device)
    lengths = active.sum(1)
    n = max(1, int(lengths.max()))
    rows = positions.expand_as(active).masked_fill(~active, active.shape[1]).sort(1).values[:, :n]
    return rows.clamp_max(active.shape[1]-1), positions[:n] < lengths[:, None]


def _prefix_suffix(model, features, event_times, valid):
    """Compute prefixes and reversed suffixes together; skip absent events."""
    b, k = valid.shape
    arange = torch.arange(k, device=valid.device)
    counts = valid.sum(1)
    back = (counts[:, None] - 1 - arange).clamp_min(0)
    rows = torch.arange(b, device=valid.device)[:, None]
    gru = model.ingestion
    ig = F.linear(features, gru.weight_ih, gru.bias_ih)
    inputs = torch.cat((ig, ig[rows, back]), 0).transpose(0, 1).contiguous()
    times = torch.cat((event_times, event_times[rows, back]), 0)
    valid = torch.cat((valid,valid),0)
    deltas = torch.diff(times,dim=1,prepend=times[:, :1]).masked_fill(~valid,0)
    # Precompute the signed rotation/scale for every event gap; the recurrence
    # applies exactly the same U D(delta) U^T operator as model.time_translation.
    scale = torch.exp(deltas[...,None]*model.log_radius)
    phase = deltas[...,None]*model.theta
    phase_scale = torch.polar(scale,phase).transpose(0,1).contiguous()
    states=[]
    h = features.new_zeros(2*b,model.hidden_size)
    # Padded suffixes of the compact sequence cannot be used by a query.
    # Updating those slots avoids a masked scatter in every recurrent step.
    for j in range(k):
        if j:
            spectrum = torch.view_as_complex((h @ model.U).reshape(2*b,-1,2))
            rotated = torch.view_as_real(spectrum * phase_scale[j]).flatten(1)
            h = rotated @ model.U.T
        hg = F.linear(h,gru.weight_hh,gru.bias_hh)
        if h.is_cuda:
            h, _ = torch.ops.aten._thnn_fused_gru_cell.default(inputs[j],hg,h)
        else:
            ir, iz, inn = inputs[j].chunk(3,dim=1)
            hr, hz, hn = hg.chunk(3,dim=1)
            n = torch.tanh(inn + torch.sigmoid(ir+hr)*hn)
            h = n + torch.sigmoid(iz+hz)*(h-n)
        states.append(h)
    out = torch.stack(states,dim=1)
    return out[:b], out[b:]


def predict(model, values, measured, times, context, queries):
    """Predict requested rows from observed channel entries. Request times may be exterior."""
    batch = torch.arange(len(values),device=values.device)[:,None]
    ev, valid = _indices(context)
    allowed = measured[batch,ev] & valid[...,None]
    x = torch.where(allowed, values[batch,ev], 0)
    et = times[batch,ev]
    features = torch.cat((x,allowed.to(x.dtype)),dim=-1)
    lhs, rhs = _prefix_suffix(model,features,et,valid)
    ncontext = context.sum(1)[:,None]
    left_count = context.cumsum(1)[batch,queries]
    right_count = ncontext - left_count
    qtime = times[batch,queries]
    def at_query(states, state_idx, time_idx, exists):
        safe = state_idx.clamp(0,ev.shape[1]-1)
        elapsed = torch.where(exists,qtime-et[batch,time_idx.clamp(0,ev.shape[1]-1)],0)
        h = model.time_translation(states[batch,safe].reshape(-1,model.hidden_size),
                                   elapsed.flatten()).reshape(*queries.shape,model.hidden_size)
        return torch.where(exists[...,None],h,0)
    left = at_query(lhs,left_count-1,left_count-1,left_count>0)
    right = at_query(rhs,right_count-1,left_count,right_count>0)
    denom=(left_count.gt(0).to(x.dtype)+right_count.gt(0).to(x.dtype)).clamp_min(1)
    return model.output_projection((left+right)/denom[...,None])


def batch_errors(model, batch, context):
    values = batch[:, :, :model.input_size]
    measured = batch[:, :, model.input_size:-1].bool()
    # The native P12 loader pads the packed union of timestamps with zeros.
    # Missing channels have no target and unobserved values never enter the GRU.
    query, valid = _indices(measured.any(-1) & ~context)
    rows = torch.arange(len(batch),device=batch.device)[:,None]
    target_mask = measured[rows,query] & valid[...,None]
    pred = predict(model,values,measured,batch[:,:,-1],context,query)
    return pred[target_mask],values[rows,query][target_mask]


def write(path,data):
    tmp=path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data,indent=2,allow_nan=False)+"\n")
    tmp.replace(path)


def save(path,data):
    tmp=path.with_suffix(".tmp")
    torch.save(data,tmp)
    tmp.replace(path)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def train_epoch(model,optimizer,data,masks,size):
    model.train()
    for b,m in zip(data.split(size),masks.split(size),strict=True):
        optimizer.zero_grad(set_to_none=True)
        pred,target=batch_errors(model,b,m)
        diff=(pred-target)
        loss=diff.square().mean()+model.parseval_loss()
        if not torch.isfinite(loss):
            raise FloatingPointError("Nonfinite training loss")
        loss.backward()
        optimizer.step()
        model.post_step()


@torch.inference_mode()
def evaluate(model,data,masks,size,collect=False):
    model.eval()
    samples=0
    sums=torch.zeros(2,dtype=torch.float64,device=data.device)
    outputs=[]
    for b,m in zip(data.split(size),masks.split(size),strict=True):
        pred,target=batch_errors(model,b,m)
        err=(pred-target).double()
        sums+=torch.stack((err.abs().sum(),err.square().sum()))
        samples+=len(err)
        if collect:
            outputs.append(pred.cpu())
    mae,mse=(sums/samples).tolist()
    if not np.isfinite([mae,mse]).all():
        raise FloatingPointError("Nonfinite held-out score")
    return dict(mae=mae,mse=mse,count=samples), torch.cat(outputs).numpy() if collect else None


def fit_one(cohort,dev,val,val_mask,test,test_mask,args,seed,folder,signature):
    folder.mkdir(exist_ok=True,parents=True)
    file=folder/"fit.json"
    if file.exists():
        record=json.loads(file.read_text())
        if record["signature"]!=signature or record["checkpoint_sha256"]!=digest(folder/"best.pt"):
            raise ValueError(f"Incompatible result {file}")
        return
    torch.manual_seed(seed)
    model=build(args.width).to(args.device)
    optimizer=torch.optim.Adam(model.parameters(),lr=args.lr)
    history=[]; best=float("inf"); best_epoch=0
    statepath=folder/"training.pt"
    if statepath.is_file():
        state=torch.load(statepath,map_location="cpu",weights_only=True)
        if state["signature"]!=signature or state["seed"]!=seed:
            raise ValueError("Incompatible epoch checkpoint")
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        history=state["history"]; best_epoch=state["best_epoch"]; best=state["best"]
    started=time.monotonic()
    for epoch in range(len(history)+1,args.max_epochs+1):
        if len(history)-best_epoch>=args.patience:
            break
        masks=cohort.train_masks(epoch,seed=seed).to(args.device)
        train_epoch(model,optimizer,dev,masks,args.batch_size)
        metrics,_=evaluate(model,val,val_mask,100)
        history.append(metrics["mse"])
        if metrics["mse"]<best:
            best=metrics["mse"]; best_epoch=epoch
            save(folder/"best.pt",model.state_dict())
        save(statepath,dict(model=model.state_dict(),optimizer=optimizer.state_dict(),
                            history=history,best=best,best_epoch=best_epoch,signature=signature,seed=seed))
        print(f"seed {seed} epoch {epoch} validation {metrics['mse']:.6f} best {best_epoch}",flush=True)
    model.load_state_dict(torch.load(folder/"best.pt",map_location=args.device,weights_only=True))
    metrics,pred=evaluate(model,test,test_mask,5,True)
    check,_=evaluate(model,val,val_mask,100)
    if not np.isclose(check["mse"],best,rtol=1e-6):
        raise RuntimeError("Reloaded validation does not match chosen checkpoint")
    np.savez_compressed(folder/"predictions.npz",pred=pred)
    write(file,dict(seed=seed,model="DTAMI-C",signature=signature,epochs=len(history),best_epoch=best_epoch,
                    validation_mse=best,validation_history=history,parameters=sum(p.numel() for p in model.parameters()),
                    test=metrics,checkpoint_sha256=digest(folder/"best.pt"),predictions_sha256=digest(folder/"predictions.npz")))
    statepath.unlink(missing_ok=True)
    print(f"seed {seed} complete {metrics}, elapsed {time.monotonic()-started:.1f} s",flush=True)


def main():
    from .data import load_cohort
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--seeds",type=int,nargs="+",default=SEEDS)
    cli.add_argument("--output",type=Path,default=OUT)
    cli.add_argument("--device",default="cuda",choices=("cpu","cuda"))
    for name,value in DEFAULTS.items():
        cli.add_argument("--"+name.replace("_","-"),type=type(value),default=value)
    args=cli.parse_args()
    settings={key:getattr(args,key) for key in DEFAULTS}
    if args.output.resolve()==OUT and (settings!=DEFAULTS or not set(args.seeds).issubset(SEEDS)):
        raise ValueError("Pilot settings require a separate output directory")
    args.output.mkdir(parents=True,exist_ok=True)
    torch.set_num_threads(1)
    co=load_cohort()
    val_mask=co.eval_masks("validation").to(args.device)
    test_mask=co.eval_masks("test").to(args.device)
    import experiments.shukla_physionet.data as data
    sources=[Path(__file__),Path(data.__file__),ROOT/"models/DTAMI_C.py",ROOT/"models/DTAMI_C_Interpolation.py"]
    doc=dict(data=co.provenance,settings=settings,fit_seeds=list(SEEDS),model="DTAMI-C",
             training="Full released 6400 pool, fresh initialization, upstream training masks; lowest validation pooled MSE on release's overlapping 1280-trajectory validation subset with fixed validation masks.",
             evaluation="Test context keeps floor(0.5 * observed times); evaluate all originally measured scalar values on remaining times. Pooled MAE and MSE in archive units. No predictive density.",
             direction="Signed left and right states averaged before shared readout; sole state outside context range; zero latent state if context is empty.",
             validation_mask_sha256=hashlib.sha256(val_mask.cpu().numpy().tobytes()).hexdigest(),
             test_mask_sha256=hashlib.sha256(test_mask.cpu().numpy().tobytes()).hexdigest(),
             code_sha256={str(p.relative_to(ROOT)):digest(p) for p in sources},
             host=platform.node(),torch=str(torch.__version__),numpy=np.__version__,device=args.device)
    signature=hashlib.sha256(json.dumps(doc,sort_keys=True).encode()).hexdigest()
    with (args.output/"manifest.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        path=args.output/"protocol.json"
        if path.exists() and json.loads(path.read_text())!=doc:
            raise ValueError("Incompatible run directory")
        write(path,doc)
    dev,val,test=(co.splits[k].to(args.device) for k in ("train","validation","test"))
    for seed in args.seeds:
        folder=args.output/str(seed); folder.mkdir(exist_ok=True)
        with (folder/"lock").open("a") as lock:
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
            fit_one(co,dev,val,val_mask,test,test_mask,args,seed,folder,signature)
        with (args.output/"manifest.lock").open("a") as lock:
            fcntl.flock(lock,fcntl.LOCK_EX)
            fits=[json.loads(f.read_text()) for s in SEEDS if (f:=args.output/str(s)/"fit.json").exists()]
            result=dict(seeds=[f["seed"] for f in fits],fit_seeds=list(SEEDS),test_count=fits[0]["test"]["count"],
                        parameters=fits[0]["parameters"])
            for metric in ("mse","mae"):
                vs=[f["test"][metric] for f in fits]; result[metric]=dict(mean=float(np.mean(vs)),
                      sd=float(np.std(vs,ddof=1)) if len(vs)>1 else None)
            write(args.output/"summary.json",result)


if __name__=="__main__":
    main()
