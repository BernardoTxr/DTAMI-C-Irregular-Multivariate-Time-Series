"""Build the standalone forecast explorer from the two validated replay exports."""
import argparse
import json
from pathlib import Path
from statistics import mean

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
STUDIES = {
    "HumanActivity": ("human_activity_forecasting", "HyperIMTS", 218, 5910),
    "USHCN": ("ushcn_efficiency", "Warpformer", 112, 369),
}


def load_replay(study):
    folder, peer, window_count, target_count = STUDIES[study]
    path = ROOT / "storage" / folder / "diagnostics/forecast.json"
    data = json.loads(path.read_text())
    windows = data["windows"]
    if (len({w["id"] for w in windows}) != len(windows) or len(windows) != window_count
            or sum(len(w["targets"]) for w in windows) != target_count):
        raise ValueError(f"{study}: incorrect test set")
    if set(data["models"]) != {"DTAMI_C", "LastObservation", peer}:
        raise ValueError(f"{study}: incorrect models")
    for model, seeds in data["models"].items():
        for seed in seeds:
            errors = []
            for w in windows:
                values = w["predictions"][model][seed]
                for pred, (_, _, actual) in zip(values, w["targets"], strict=True):
                    errors.append(pred - actual)
            scores = data["metrics"][model][seed]
            if (abs(mean(x*x for x in errors) - scores["mse"]) > 1e-6
                    or abs(mean(map(abs, errors)) - scores["mae"]) > 1e-6):
                raise ValueError(f"{study}: score mismatch for {model}/{seed}")
    return data


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path,
                        default=ROOT / "storage/forecast_diagnostics/forecast-diagnostics.html")
    args = parser.parse_args()
    payload = json.dumps({study: load_replay(study) for study in STUDIES},
                         separators=(",", ":"), allow_nan=False).replace("<", r"\u003c")
    template = (HERE / "viewer.html").read_text()
    if template.count("__DATA__") != 1:
        raise ValueError("Missing or repeated data placeholder")
    args.output.parent.mkdir(exist_ok=True, parents=True)
    args.output.write_text(template.replace("__DATA__", payload), encoding="utf-8")
    print(args.output)


if __name__ == "__main__":
    main()
