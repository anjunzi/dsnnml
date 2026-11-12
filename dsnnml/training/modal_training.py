"""CPU modal training through the existing Trainer and RunCheckpointStore."""

import copy
import json
import math

import torch
from torch.utils.data import DataLoader, TensorDataset

from dsnnml.models.transition_layer import ModalTruncationCompensator
from dsnnml.training.modal_data import prepare_modal_partitions
from dsnnml.training.trainer import Trainer, TrainerConfig


def _validate_config(config):
    if not isinstance(config, TrainerConfig):
        raise ValueError("modal config must be TrainerConfig")
    if config.device != "cpu" or config.optimizer != "adamw" or config.lr_scheduler not in ("none", "cosine"):
        raise ValueError("modal training supports cpu, adamw and none/cosine scheduler only")
    for name in ("epochs", "early_stopping_patience", "log_every"):
        value = getattr(config, name)
        if type(value) is not int or value < 1:
            raise ValueError(name + " must be a positive integer")
    for name, zero_allowed in (("lr", False), ("early_stopping_min_delta", True), ("grad_clip", False)):
        value = getattr(config, name)
        if name == "grad_clip" and value is None:
            continue
        if (type(value) not in (int, float) or not math.isfinite(value)
                or value < 0 or (not zero_allowed and value == 0)):
            raise ValueError(name + " must be finite and within its supported range")


class ModalTrainingModel(ModalTruncationCompensator):
    """Raw coefficient MSE; stats are identity, not learned from validation rows."""

    def __init__(self, n_low, n_high, hidden):
        super().__init__(n_low, n_high, hidden)
        self.register_buffer("output_mean", torch.zeros(n_high))
        self.register_buffer("output_std", torch.ones(n_high))


def fit_modal_compensator(pod, snapshots, *, n_low, train_rows, validation_rows, holdout_rows,
                          config, hidden=64, seed=0, batch_size=16, resume_store=None,
                          resume_source_root=None, resume_source_job_id="", require_resume=False,
                          cancellation_token=None, event_logger=None, source_evidence=None,
                          defer_checkpoint_cleanup=False):
    """Internal owned-tensor entry point; not an external artifact admission API."""
    config = copy.deepcopy(config)
    _validate_config(config)
    if type(defer_checkpoint_cleanup) is not bool:
        raise ValueError("defer_checkpoint_cleanup must be boolean")
    if (type(seed) is not int or not 0 <= seed < 2**32
            or type(batch_size) is not int or batch_size < 1
            or type(hidden) is not int or not 1 <= hidden <= 1024):
        raise ValueError("invalid modal seed, batch size or hidden width")
    if cancellation_token is not None:
        cancellation_token.raise_if_requested("modal_prepare")
    partitions, identity = prepare_modal_partitions(pod, snapshots, n_low=n_low,
        train_rows=train_rows, validation_rows=validation_rows, holdout_rows=holdout_rows)
    source = copy.deepcopy(source_evidence)
    if source is not None:
        if not isinstance(source, dict) or source.get("numeric_identity") != identity:
            raise ValueError("modal source evidence differs from actual numeric identity")
        # Restrict recovery metadata to finite portable JSON; no arbitrary objects.
        json.dumps(source, sort_keys=True, allow_nan=False)
    # Avoid changing the caller's global random stream even on interrupted fits.
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        model = ModalTrainingModel(n_low, identity["supervision"]["n_high"], hidden)
        loaders = [DataLoader(TensorDataset(*partitions[name]), batch_size=batch_size,
                    shuffle=name == "train", num_workers=0,
                    generator=torch.Generator().manual_seed(seed + index))
                   for index, name in enumerate(("train", "validation"))]
        fingerprint = dict(contract="modal-training-v1", data=identity, hidden=hidden,
                           seed=seed, loss="raw-coefficient-mse")
        if source is not None:
            fingerprint["source"] = source
        result = Trainer(config).fit(model, *loaders, resume_store=resume_store,
            resume_source_root=resume_source_root, resume_source_job_id=resume_source_job_id,
            require_resume=require_resume, exact_cpu_resume=True, data_fingerprint=fingerprint,
            cancellation_token=cancellation_token, event_logger=event_logger,
            defer_checkpoint_cleanup=defer_checkpoint_cleanup)
    return model, result, fingerprint
