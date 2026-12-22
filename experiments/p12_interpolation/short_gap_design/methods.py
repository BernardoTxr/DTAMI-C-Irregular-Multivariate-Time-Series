"""Fixed-query estimators for the two-hour HR and temperature interpolation task."""

from experiments.p12_interpolation import methods as common
from models.mTAN import Model as MTAN, ReconstructionLoss


MODELS = common.MODELS
DEFAULT_WIDTHS = common.DEFAULT_WIDTHS
post_step = common.post_step


class _EpochReconstructionLoss(ReconstructionLoss):
    """Supply the training epoch to the native mTAN importance-weighted loss."""

    training_epoch = 1

    def forward(self, **kwargs):
        return super().forward(current_epoch=self.training_epoch, **kwargs)


def build_model(name, n_features, *, hidden_size=None):
    model = common.build_model(name, n_features, hidden_size=hidden_size)
    if isinstance(model, MTAN):
        native = model.reconstruction_loss_fn
        model.reconstruction_loss_fn = _EpochReconstructionLoss(
            std=native.std, norm=native.norm, k_iwae=native.k_iwae, kl_coef=native.kl_coef
        )
    return model


def _query_batch(batch):
    # The shared estimators call their request grid "score_mask". Expose only
    # context and the four predetermined requests, even if labels are absent.
    return {
        "x": batch["x"],
        "visible_mask": batch["visible_mask"],
        "times": batch["times"],
        "gap_start": batch["gap_start"],
        "gap_end": batch["gap_end"],
        "score_mask": batch["query_mask"],
    }


def predict(model, batch):
    """Produce dense predictions using the same two requested hours in every method."""
    return common.predict(model, _query_batch(batch))


def training_loss(model, batch, *, epoch):
    """Evaluate the model's training objective on observed requested outputs."""
    if not isinstance(epoch, int) or epoch < 1:
        raise ValueError("epoch must be a positive, one-based integer")
    request = _query_batch(batch)
    supervised = batch["score_mask"] & batch["query_mask"]
    if isinstance(model, MTAN):
        model.reconstruction_loss_fn.training_epoch = epoch
        # The imputation decoder evaluates all 48 hours and all channels from
        # context alone. Its native loss alone consumes labels and their mask.
        request["score_mask"] = supervised
        request["target"] = batch["target"]
        return common.training_loss(model, request)
    output = common._output(model, request, train=True)
    residual = output["pred"][supervised] - batch["target"][supervised]
    return residual.square().mean() + output.get("regularization", 0)
