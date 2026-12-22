"""Fit the same two-sided classical reference to each independent shifted spectrum."""
import argparse
import sys
from pathlib import Path

import numpy as np
from estimator import P, fit, predict
from run_reference import BASE, check_gradient, sha, source_info, write

sys.path.insert(0, str(BASE / "spectrum_shift"))
import experiment as shifted


def visible_sides(data):
    times = data["t_all"].numpy()[:, :, 0]
    noisy = data["noisy_all"].numpy()
    q = data["y_mark"].numpy()[:, :, 0]
    left = times < q[:, :1]
    right = times > q[:, -1:]
    if not (np.all(left.sum(1) == 24) and np.all(right.sum(1) == 12)):
        raise ValueError("Incomplete visible bracket or unexpected query grid")
    mask = left | right
    return (times[mask].reshape(len(q), 36), noisy[mask].reshape(len(q), 36, noisy.shape[-1]))


def main(output):
    output.mkdir(exist_ok=True, parents=True)
    truth = shifted.triplets()
    fits = {}
    for corpus, split_seeds in shifted.PLAN["split_seeds"].items():
        # The corpus parameters are provided to the simulation generator only.
        train = shifted.split(truth[corpus], split_seeds, "train")
        t, y = visible_sides(train)
        check_gradient(t, y)
        fits[corpus] = fit(t, y)
        write(output / f"fit_{corpus}.json", fits[corpus])
    summaries = {}
    for corpus, solution in fits.items():
        split_seeds = shifted.PLAN["split_seeds"][corpus]
        test = shifted.split(truth[corpus], split_seeds, "test")
        t, y = visible_sides(test)
        q = test["y_mark"].numpy()[:, :, 0]
        clean = test["clean"].numpy().astype(float)
        forecast = predict(solution, t, y, q)
        weight = (t[:, 24:25] - q)/(t[:, 24:25] - t[:, 23:24])
        linear = weight[:, :, None]*y[:, 23:24] + (1-weight[:, :, None])*y[:, 24:25]
        error = np.mean((forecast-clean)**2, axis=(1, 2))
        baseline = np.mean((linear-clean)**2, axis=(1, 2))
        f = np.array(solution["f"])
        d = np.array(solution["decay"])
        frequency_error = np.abs(f - truth[corpus])
        rate_error = np.abs(d - shifted.PARENT["decay_rates"])
        rng = np.random.default_rng(P["bootstrap_seed"])
        boot = rng.integers(0, len(q), (P["bootstrap_draws"], len(q)))
        ci = lambda x: np.quantile(x[boot].mean(axis=1), [.025, .975]).tolist()
        scores_path = output / f"series_{corpus}.npz"
        np.savez_compressed(scores_path, classical_mse=error, linear_mse=baseline)
        summaries[corpus] = dict(train=shifted.PARENT["split_sizes"]["train"], test=len(q), queries=q.shape[1], split_seeds=split_seeds,
            true_frequency=truth[corpus].tolist(), fitted_frequency=f.tolist(), frequency_absolute_error=frequency_error.tolist(),
            frequency_mae=float(frequency_error.mean()), all_within_tolerance=bool(np.all(frequency_error<=shifted.PLAN["frequency_tolerance"])),
            fitted_damping=d.tolist(), decay_mae=float(rate_error.mean()), clean_gap_mse=float(error.mean()),
            clean_gap_mse_ci95=ci(error), linear_gap_mse=float(baseline.mean()),
            classical_minus_linear_ci95=ci(error-baseline), series_sha256=sha(scores_path))
    details = dict(protocol="Same fixed classical estimator as original cohort. Separate fresh shared-parameter fit for each corpus.",
        sources=source_info(), shifted_source=shifted.sources(), script_sha256=sha(Path(__file__)),
        cohorts=summaries, frequency_tolerance=shifted.PLAN["frequency_tolerance"])
    write(output / "summary.json", details)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output",type=Path,required=True)
    main(parser.parse_args().output)
