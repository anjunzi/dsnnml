"""Owned sample order and loss cursor for complete-update CNN recovery."""

from __future__ import annotations

import math

import torch


def start_epoch(generator, count):
    state = generator.get_state().clone()
    return {"permutation": torch.randperm(count, generator=generator),
            "permutation_rng_state": state, "cursor": 0, "train_total": 0.0}


def validate_progress(progress, *, count, batch_size, completed_batches, generator_state):
    """Validate without changing the caller's generator or training state."""
    if type(completed_batches) is not int or completed_batches < 0:
        raise ValueError("invalid CNN completed batch count")
    if progress is None:
        if completed_batches:
            raise ValueError("CNN batch count without a partial epoch")
        return 0
    if not isinstance(progress, dict) or set(progress) != {
        "permutation", "permutation_rng_state", "cursor", "train_total"
    }:
        raise ValueError("invalid CNN batch progress fields")
    cursor, total = progress["cursor"], progress["train_total"]
    if (type(cursor) is not int or not 1 <= cursor <= count
            or (cursor != count and cursor % batch_size)
            or completed_batches != math.ceil(cursor / batch_size)
            or type(total) not in (int, float) or not math.isfinite(total) or total < 0):
        raise ValueError("invalid CNN completed batch cursor or loss")
    order, state = progress["permutation"], progress["permutation_rng_state"]
    if (not torch.is_tensor(order) or order.device.type != "cpu" or order.dtype != torch.int64
            or order.layout != torch.strided or order.shape != (count,)
            or not torch.is_tensor(state) or state.device.type != "cpu"
            or state.dtype != torch.uint8 or state.shape != torch.get_rng_state().shape):
        raise ValueError("invalid CNN sample order or permutation RNG")
    generator = torch.Generator().set_state(state)
    expected = torch.randperm(count, generator=generator)
    if not torch.equal(order, expected) or not torch.equal(generator.get_state(), generator_state):
        raise ValueError("CNN sample order does not match its RNG states")
    return completed_batches
