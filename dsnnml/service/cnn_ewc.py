"""Prepare EWC from an already verified native parent and its pinned train rows.

Internal only: callers must decode the parent with read_pinned_snapshot first.
This does not authenticate a supplied dictionary or authorize candidate training.
"""

import json
import math

from dsnnml.domain.candidate_assessment import validate_assessment_artifact
from dsnnml.domain.cnn_ewc import MAX_BATCH_SIZE, MAX_ELEMENTS, MAX_SAMPLES
from dsnnml.service.candidate_assessment import open_assessment_dataset
from dsnnml.service.cnn_incremental import validate_parent_snapshot


def prepare_context_ewc(context, parameters, model, dataset_sha256):
    """Reopen the pinned service parent; return fresh immutable importance evidence."""
    from dsnnml.service.parent_snapshot import read_pinned_snapshot

    spec = parameters["incremental"]
    root = context.runtime.local_workspace()
    parent = root.parent / spec["parent_job_id"]
    if parent.resolve() != parent or parent == root or parent.parent != root.parent:
        raise ValueError("EWC parent must be a different service-owned Run")
    payload = read_pinned_snapshot(parent, spec, "CNNFieldEncoder")
    def check(point):
        if context.cancellation_token is not None:
            context.cancellation_token.raise_if_requested(point)
    ewc, evidence = prepare_parent_ewc(model, payload, parameters,
        spec["ewc"]["old_training_data"], dataset_sha256,
        lambda_ewc=spec["ewc"]["lambda_ewc"], sample_count=spec["ewc"]["sample_count"],
        batch_size=spec["ewc"]["batch_size"], workspace=root, check=check)
    evidence["parent"] = {key: spec[key] for key in ("parent_job_id", "checkpoint_sha256", "model_sha256")}
    return ewc, evidence


def validate_ewc_restore(payload, ewc, evidence):
    """Compare saved state to bounded recomputation before restoring live training.

    First version deliberately rechecks old data and recomputes importance on retry;
    it never estimates at resumed candidate weights or silently drops regularization.
    """
    import torch

    if json.dumps(payload.get("ewc_evidence"), sort_keys=True, allow_nan=False) != json.dumps(evidence, sort_keys=True, allow_nan=False):
        raise ValueError("CNN EWC checkpoint evidence mismatch")
    expected = ewc.state_dict()
    from dsnnml.training.online import EWC
    validated = EWC(ewc.model, ewc.lambda_ewc)
    validated.load_state_dict(payload.get("ewc_state"))
    actual = validated.state_dict()
    if (actual["batches_seen"] != expected["batches_seen"]
            or any(not torch.equal(actual[role][name], tensor)
                   for role in ("anchor", "fisher") for name, tensor in expected[role].items())):
        raise ValueError("CNN EWC checkpoint importance mismatch")


def prepare_parent_ewc(model, parent_snapshot, parameters, old_training_data,
                       candidate_dataset_sha256, *, lambda_ewc, sample_count,
                       batch_size, workspace=None, check=lambda point: None):
    """Return (EWC, evidence) without optimizer updates or validation/test fitting.

    CPU only. Use exactly the first sample_count train rows, without shuffle.
    An explicit count larger than the train split fails, rather than truncating.
    Statistical importance is an equal mean of batch-MSE squared gradients,
    not a per-sample Fisher. Production fingerprinting must bind this evidence.
    """
    import numpy as np
    import torch

    from dsnnml.training.online import EWC

    if type(sample_count) is not int or not 1 <= sample_count <= MAX_SAMPLES:
        raise ValueError("EWC sample_count must be an integer in [1, 1024]")
    if type(batch_size) is not int or not 1 <= batch_size <= MAX_BATCH_SIZE:
        raise ValueError("EWC batch_size must be an integer in [1, 32]")
    if any(p.device.type != "cpu" for p in model.parameters()):
        raise ValueError("CNN EWC preparation currently requires CPU")
    ewc = EWC(model, lambda_ewc)
    ref = validate_assessment_artifact(old_training_data, parameters, role="ewc.old_training_data")
    current = model.state_dict()
    means = validate_parent_snapshot(parent_snapshot, parameters, current, candidate_dataset_sha256)
    if ref.checksum[7:].lower() != parent_snapshot["dataset_sha256"]:
        raise ValueError("EWC old data must match the parent training dataset checksum")
    for name, value in current.items():
        # load_parent resets BN batch counters; these do not affect eval-mode inference.
        if not name.endswith("num_batches_tracked") and not torch.equal(value, parent_snapshot["state_dict"][name]):
            raise ValueError("EWC importance must be computed at the inherited parent weights")
    input_mean, input_scale, output_mean, output_scale = means
    with open_assessment_dataset(old_training_data, parameters, workspace=workspace, check=check) as (_, data):
        if sample_count > len(data.train_grids):
            raise ValueError("EWC sample_count exceeds parent train split")
        width = math.prod(data.train_grids.shape[1:]) + len(parameters["output_variables"])
        if width * sample_count > MAX_ELEMENTS:
            raise ValueError("EWC selected data exceeds numeric element budget")
        channel_shape = (1, -1) + (1,) * len(data.spatial_shape)

        def batches():
            for start in range(0, sample_count, batch_size):
                check("cnn_ewc_train_batch")
                stop = min(start + batch_size, sample_count)
                x = torch.from_numpy(np.array(data.train_grids[start:stop], copy=True))
                y = torch.from_numpy(np.array(data.train_targets[start:stop], copy=True))
                x = (x - input_mean.reshape(channel_shape)) / input_scale.reshape(channel_shape)
                y = (y - output_mean) / output_scale
                if not torch.isfinite(x).all() or not torch.isfinite(y).all():
                    raise ValueError("EWC normalized train rows must be finite")
                yield x, y

        def loss(module, x, y):
            predictions = module(x)
            if predictions.shape != y.shape:
                raise ValueError("EWC predictions must match targets without broadcasting")
            return torch.nn.functional.mse_loss(predictions, y)

        ewc.consolidate(batches(), loss)
        check("cnn_ewc_consolidated")
    # The shared context has rehashed the old data before returning any state.
    evidence = {
        "contract_id": "cnn-parent-train-ewc-v1",
        "runtime": {
            "torch_version": str(torch.__version__),
            "torch_threads": torch.get_num_threads(),
            "mkldnn_enabled": torch.backends.mkldnn.enabled,
            "deterministic_algorithms": torch.are_deterministic_algorithms_enabled(),
        },
        "old_training_data": ref.to_dict(),
        "parent_dataset_sha256": parent_snapshot["dataset_sha256"],
        "split": "train", "row_selection": "first_n_in_stored_order",
        "sample_count": sample_count, "batch_size": batch_size,
        "batches_seen": ewc.state.batches_seen,
        "estimator": "equal_mean_of_squared_batch_mean_mse_gradients",
        "normalization": "frozen_parent_training_statistics",
        "lambda_ewc": float(lambda_ewc), "device": "cpu",
        "source_truth_verified": False, "execution_authorized": False,
    }
    return ewc, evidence
