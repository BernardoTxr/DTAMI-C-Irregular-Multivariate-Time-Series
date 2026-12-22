"""Verify the appendix parameter counts and float32 weight footprints on CPU."""
from types import SimpleNamespace

import torch

from models.DTAMI_C import Model as ForecastModel
from models.DTAMI_C_Interpolation import Model as InterpolationModel


def inventory(model):
    def trainable_count(parameters):
        return sum(p.numel() for p in parameters if p.requires_grad)

    spectral = trainable_count([model.U, model.theta, model.log_radius])
    gru = trainable_count(model.ingestion.parameters())
    readout = trainable_count(model.output_projection.parameters())
    parameters = [p for p in model.parameters() if p.requires_grad]
    total = sum(p.numel() for p in parameters)
    if spectral + gru + readout != total:
        raise ValueError("The component inventory does not account for every trainable parameter.")
    if any(p.dtype != torch.float32 for p in parameters):
        raise ValueError("The reported footprint assumes float32 weights.")
    weight_mib = sum(p.numel() * p.element_size() for p in parameters) / (1024 ** 2)
    return spectral, gru, readout, total, weight_mib


def main():
    print("Study                 K   H   Spectral      GRU   Readout    Total   FP32 MiB")
    for study, k, h in (
        ("Signal recovery", 3, 6), ("USHCN", 5, 64),
        ("Human Activity", 12, 64), ("PhysioNet", 41, 64),
    ):
        config = SimpleNamespace(enc_in=k, d_model=h, pred_len=1, pred_len_max_irr=None,
                                 task_name="short_term_forecast")
        counts = inventory(ForecastModel(config))
        config.task_name = "interpolation"
        if inventory(InterpolationModel(config)) != counts:
            raise ValueError(f"{study}: the forecasting and interpolation counts differ.")
        spectral, gru, readout, total, weight_mib = counts
        expected = (h*h + h, 3*h*(2*k + h + 2), k*(h + 1))
        if (spectral, gru, readout) != expected:
            raise ValueError(f"{study}: module counts differ from the analytical formula.")
        print(f"{study:19} {k:3} {h:3} {spectral:10,} {gru:8,} {readout:9,} "
              f"{total:8,} {weight_mib:10.6f}")


if __name__ == "__main__":
    main()
