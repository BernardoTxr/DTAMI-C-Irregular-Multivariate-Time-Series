"""Known-physics posterior-mean predictions and conditional Bayes MSE for clean positions."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from data import HERE, PROTOCOL, band_means, design, lead_mse, load_split, normal_modes


def conditional_oracle(x, x_mask, x_mark, y_mark):
    """Condition the true Gaussian prior on the visible prefix only, for each record."""
    values = np.asarray(x, dtype=np.float64)
    observed = np.asarray(x_mask, dtype=bool)
    times = np.asarray(x_mark)[..., 0]
    queries = np.asarray(y_mark)[..., 0]
    r = PROTOCOL["context"]["noise_sd"] ** 2
    state_dim = 2 * values.shape[-1]
    eye = np.eye(state_dim)
    means, variances = [], []
    for sample, mask, prefix_times, query_times in zip(values, observed, times, queries, strict=True):
        # Each retained row predicts one scalar observation from the common latent state.
        h = design(prefix_times)[mask]
        measurements = sample[mask]
        information = eye + (h.T @ h) / r
        chol = np.linalg.cholesky(information)
        posterior_mean = np.linalg.solve(chol.T, np.linalg.solve(chol, h.T @ measurements / r))
        forecast = design(query_times)
        means.append(forecast @ posterior_mean)
        rows = forecast.reshape(-1, state_dim)
        factors = np.linalg.solve(chol, rows.T)
        variances.append((factors ** 2).sum(axis=0).reshape(forecast.shape[:2]))
    return np.stack(means), np.stack(variances)


def last_observed(x, x_mask):
    """Carry each mass's last noisy displacement; use the prior mean for an unobserved mass."""
    x = np.asarray(x)
    mask = np.asarray(x_mask, dtype=bool)
    latest = np.where(mask, np.arange(mask.shape[1])[None, :, None], -1).max(axis=1)
    last = np.take_along_axis(x, latest.clip(min=0)[:, None, :], axis=1)[:, 0, :]
    return np.where(latest >= 0, last, 0)


def verify_physics():
    modes, omega = normal_modes()
    n = len(omega)
    stiffness = 2 * np.eye(n) - np.eye(n, k=1) - np.eye(n, k=-1)
    k_over_m = (np.pi / np.sin(np.pi / (2 * (n + 1)))) ** 2
    np.testing.assert_allclose(modes.T @ modes, np.eye(n), atol=1e-14)
    np.testing.assert_allclose(k_over_m * stiffness @ modes, modes * omega ** 2, atol=1e-12)
    projection = design(np.array([-3.0, -0.75, 0.0, 0.5, 1.0, 3.75]))
    np.testing.assert_allclose((projection ** 2).sum(axis=-1), 1.0, atol=1e-14)


def verify_oracle(test, mean, variance):
    # Independently condition in observation space for distinct held-out grid/mask designs.
    noise_var = PROTOCOL["context"]["noise_sd"] ** 2
    for i in [0, len(mean) // 2, len(mean) - 1]:
        mask = test["x_mask"][i].numpy().astype(bool)
        h = design(test["x_mark"][i, :, 0].numpy())[mask]
        measurements = test["x"][i].numpy()[mask]
        g = design(test["y_mark"][i, :, 0].numpy()).reshape(-1, h.shape[-1])
        obs_cov = h @ h.T + noise_var * np.eye(len(measurements))
        cross = g @ h.T
        direct = cross @ np.linalg.solve(obs_cov, measurements)
        conditional_var = (g * g).sum(axis=1) - (cross * np.linalg.solve(obs_cov, cross.T).T).sum(axis=1)
        np.testing.assert_allclose(mean[i].ravel(), direct, atol=5e-12)
        np.testing.assert_allclose(variance[i].ravel(), conditional_var, atol=5e-12)
    if not ((variance > 0) & (variance <= 1)).all():
        raise ValueError("Invalid posterior position variance")
    # Prove the oracle interface ignores arbitrary values in masked input coordinates.
    probe = {key: value[:2] for key, value in test.items() if key != "y"}
    probe["x"] = probe["x"].clone()
    probe["x"][probe["x_mask"] == 0] = 1234567.0
    check_mean, check_var = conditional_oracle(**probe)
    np.testing.assert_array_equal(mean[:2], check_mean)
    np.testing.assert_array_equal(variance[:2], check_var)
    # Persistence's zero-prior fallback is defined even on a prefix missing an entire channel.
    testmask = np.array([[[0, 1], [0, 0]]])
    np.testing.assert_array_equal(last_observed([[[7.0, 2.0], [9.0, 11.0]]], testmask), [[0.0, 2.0]])


def summarize(per_lead):
    return {"by_band": band_means(per_lead), "by_lead": per_lead.tolist()}


def split_digest(batch):
    result = hashlib.sha256()
    for key in sorted(batch):
        values = batch[key].numpy()
        result.update(key.encode())
        result.update(str(values.shape).encode())
        result.update(values.dtype.str.encode())
        result.update(values.tobytes(order="C"))
    return result.hexdigest()


def run(output):
    verify_physics()
    hashes = {}
    for split in PROTOCOL["split"]:
        batch = load_split(split)
        times = batch["x_mark"].numpy()
        masks = batch["x_mask"].numpy().astype(bool)
        assert np.all(np.diff(times, axis=1) > 0) and np.all(times < 0)
        assert np.all(masks.sum(axis=-1) == 2) and np.all(batch["x"].numpy()[~masks] == 0)
        expected = 128 if split == "test" else 32
        assert np.array_equal(batch["y_mark"][0, :, 0].numpy(), np.arange(1, expected + 1) / 32)
        hashes[split] = split_digest(batch)
    test = load_split("test")
    inputs = {key: test[key] for key in ["x", "x_mask", "x_mark", "y_mark"]}
    mean, variance = conditional_oracle(**inputs)
    verify_oracle(test, mean, variance)
    target = test["y"].numpy()
    persistence = np.broadcast_to(last_observed(test["x"], test["x_mask"])[:, None, :], target.shape)
    refs = {
        "oracle_floor": summarize(variance.mean(axis=(0, 2))),
        "oracle_realized": summarize(lead_mse(mean, target)),
        "persistence": summarize(lead_mse(persistence, target)),
        "zero": summarize(lead_mse(np.zeros_like(target), target)),
    }
    output.mkdir(parents=True, exist_ok=True)
    artifact = output / "oracle_test.npz"
    with artifact.with_suffix(".npz.tmp").open("wb") as file:
        np.savez_compressed(file, posterior_mean=mean, posterior_variance=variance,
                            query_times=test["y_mark"][0, :, 0].numpy())
    artifact.with_suffix(".npz.tmp").replace(artifact)
    summary = {
        "horizon_bands": PROTOCOL["forecast"]["bands"],
        "frequencies": (normal_modes()[1] / (2 * np.pi)).tolist(),
        "lead_times": test["y_mark"][0, :, 0].tolist(),
        "n_test": len(target),
        "metric": "Clean position MSE. oracle_floor is the conditional expected minimum over the test designs; oracle_realized scores the corresponding posterior mean on the sampled test trajectories.",
        "references": refs,
        "split_sha256": hashes,
        "source_sha256": {file: hashlib.sha256((HERE / file).read_bytes()).hexdigest()
                          for file in ("data.py", "oracle.py", "protocol.json")},
        "oracle_test_sha256": hashlib.sha256(artifact.read_bytes()).hexdigest(),
    }
    summary_file = output / "oracle.json"
    summary_file.with_suffix(".json.tmp").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
    summary_file.with_suffix(".json.tmp").replace(summary_file)
    print(json.dumps({key: record["by_band"] for key, record in refs.items()}, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=HERE / "results")
    run(parser.parse_args().output)
