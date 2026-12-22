"""Variable projection on irregular samples. Inputs contain visible times and measurements only."""
import json
from pathlib import Path
import numpy as np
from scipy.optimize import minimize

P = json.loads((Path(__file__).parent / "protocol.json").read_text())


def basis(t, f, d):
    phase = (2*np.pi)*t[:, :, None]*f
    env = np.exp(-t[:, :, None]*d)
    return np.concatenate([env*np.cos(phase), env*np.sin(phase)], axis=2)


def solve(x, y):
    q, r = np.linalg.qr(x, mode="reduced")
    qty = np.swapaxes(q,1,2) @ y
    return np.linalg.solve(r, qty)


def profile(params, t, y):
    f, d = np.split(params,2)
    k=len(f)
    x=basis(t,f,d)
    coef=solve(x,y)
    residual=x@coef-y
    mse=np.mean(residual**2)
    # Orthogonal least-squares residual eliminates the nuisance-coefficient derivative.
    v=np.swapaxes(np.expand_dims(t,-1)*residual,1,2)
    cos,sin=x[:,:,:k],x[:,:,k:]
    gc=np.swapaxes(v@cos,1,2)
    gs=np.swapaxes(v@sin,1,2)
    df=(2*np.pi)*(-gs*coef[:,:k] + gc*coef[:,k:]).sum((0,2))
    dd=(-gc*coef[:,:k] - gs*coef[:,k:]).sum((0,2))
    return float(mse),np.r_[df,dd]*(2/y.size)


def greedy(t,y):
    lo,hi=P["frequency_bounds_cycles"]
    grid=np.linspace(lo,hi,P["greedy_grid_size"])
    selected=[]
    for _ in range(P["modes"]):
        candidates=[]
        for f in grid:
            if any(abs(f-a)<P["min_grid_frequency_distance"] for a in selected):
                continue
            fs=np.array(selected+[f])
            design=basis(t,fs,np.full_like(fs,P["grid_decay"]))
            residual=design @ solve(design,y)-y
            candidates.append((float(np.mean(residual**2)), float(f)))
        selected.append(min(candidates)[1])
    return np.array(sorted(selected))


def fit(t,y):
    if t.ndim!=2 or y.shape[:2]!=t.shape or np.any(np.diff(t,axis=1)<=0):
        raise ValueError("Invalid visible arrays or time grid")
    t, y = t.astype(np.float64),y.astype(np.float64)
    k=P["modes"]
    fs=greedy(t[:P["grid_series"]],y[:P["grid_series"]])
    base=np.r_[fs,np.repeat(P["grid_decay"],k)]
    lows=np.r_[np.repeat(P["frequency_bounds_cycles"][0],k),np.repeat(P["decay_bounds"][0],k)]
    highs=np.r_[np.repeat(P["frequency_bounds_cycles"][1],k),np.repeat(P["decay_bounds"][1],k)]
    bounds=list(zip(lows,highs))
    rng=np.random.default_rng(P["perturbation_seed"])
    starts=[base]
    radius=np.r_[np.repeat(P["perturbation_frequency_radius"],k),np.repeat(P["perturbation_decay_radius"],k)]
    for _ in range(P["starting_perturbation_count"]):
        starts.append(np.clip(base + rng.uniform(-1,1,2*k)*radius,lows,highs))
    solutions=[]
    for x0 in starts:
        answer=minimize(profile,x0,args=(t,y),jac=True,bounds=bounds,method="L-BFGS-B",
            options={"maxiter":200,"ftol":1e-14,"gtol":1e-10,"maxls":45})
        if not np.isfinite(answer.fun):
            raise ArithmeticError("Nonfinite optimization")
        solutions.append(answer)
    best=min(solutions,key=lambda a:a.fun)
    order=np.argsort(best.x[:k])
    return dict(f=best.x[:k][order].tolist(),decay=best.x[k:][order].tolist(),train_mse=float(best.fun),
                greedy_f=fs.tolist(),starts=[dict(loss=float(a.fun),success=bool(a.success),
                message=str(a.message),iterations=int(a.nit)) for a in solutions])


def predict(model,t,y,q):
    f=np.array(model["f"])
    d=np.array(model["decay"])
    x=basis(t.astype(np.float64),f,d)
    return basis(q.astype(np.float64),f,d)@solve(x,y.astype(np.float64))
