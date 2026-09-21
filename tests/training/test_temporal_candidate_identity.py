"""Only observations actually used to learn can establish new training data."""

import copy
from dataclasses import replace

import numpy as np
import pytest
import torch

from dsnnml.training.temporal_candidate_identity import temporal_candidate_fingerprint
from dsnnml.training.temporal_field_data import TemporalFieldDataset
from dsnnml.training.temporal_windows import TemporalWindowPlan, plan_temporal_splits


def data(*, stride=1, sequence=3):
    times = np.arange(40, dtype=np.float64) * .5
    fields = np.arange(240, dtype=np.float32).reshape(40, 3, 2) / 100
    return TemporalFieldDataset(times, fields, ("pressure", "temperature"), ("a", "b", "c"),
                                plan_temporal_splits(times, sequence_length=sequence, stride=stride))


def test_canonical_identity_has_no_array_or_random_side_effects():
    source = data()
    before, rng = copy.deepcopy(source), torch.get_rng_state().clone()
    result = temporal_candidate_fingerprint(source)
    ordered = replace(source, times=np.asfortranarray(source.times), snapshots=np.asfortranarray(source.snapshots))
    assert temporal_candidate_fingerprint(ordered) == result
    assert result["kind"] == "same-grid-observed-windows-v1"
    assert all(len(result[key]) == 64 for key in ("sha256", "training_sha256", "split_sha256"))
    assert np.array_equal(source.times, before.times) and np.array_equal(source.snapshots, before.snapshots)
    assert source.plans == before.plans and torch.equal(rng, torch.get_rng_state())


@pytest.mark.parametrize("change", ["test", "validation", "time_origin", "time_step", "unused_tail", "unused_gap"])
def test_nontraining_changes_do_not_make_observed_training_new(change):
    source = data(stride=6 if change == "unused_gap" else 5 if change == "unused_tail" else 1)
    before = temporal_candidate_fingerprint(source)
    if change == "test":
        source.snapshots[source.plans["test"].start:] += 1
    elif change == "validation":
        source.snapshots[source.plans["validation"].start:source.plans["validation"].stop] += 1
    elif change == "time_origin":
        source.times[:] += 1000
    elif change == "time_step":
        source.times[:] *= 2  # A separate parent compatibility check must reject this.
    elif change == "unused_tail":
        source.snapshots[source.plans["train"].stop - 1] += 1
    else:
        source.snapshots[4:6] += 1  # L=3, stride=6 leaves these training-segment rows unused.
    after = temporal_candidate_fingerprint(source)
    assert before["sha256"] != after["sha256"]
    assert before["training_sha256"] == after["training_sha256"]
    assert before["split_sha256"] == after["split_sha256"]


@pytest.mark.parametrize("row", [0, 2, 3, 6, 9, 27])
def test_used_histories_and_targets_change_training_identity(row):
    source = data(stride=6)
    before = temporal_candidate_fingerprint(source)
    source.snapshots[row, 0, 0] += 1
    after = temporal_candidate_fingerprint(source)
    assert before["training_sha256"] != after["training_sha256"]


@pytest.mark.parametrize("change", ["points", "variables", "sequence", "stride"])
def test_axes_and_ordered_window_meaning_are_bound(change):
    source = data()
    before = temporal_candidate_fingerprint(source)
    if change == "points":
        source = replace(source, point_ids=source.point_ids[::-1])
    elif change == "variables":
        source = replace(source, field_variables=source.field_variables[::-1])
    else:
        source = data(sequence=2 if change == "sequence" else 3, stride=2 if change == "stride" else 1)
    after = temporal_candidate_fingerprint(source)
    assert before["training_sha256"] != after["training_sha256"]


@pytest.mark.parametrize("problem", ["fields_dtype", "times_dtype", "shape", "nan", "time_nan", "irregular", "reversed_time",
                                    "extra_split", "missing_split", "overlap", "gap", "uncovered", "stride", "axes"])
def test_malformed_data_cannot_be_fingerprinted(problem):
    source = data()
    if problem == "fields_dtype":
        source = replace(source, snapshots=source.snapshots.astype(np.float64))
    elif problem == "times_dtype":
        source = replace(source, times=source.times.astype(np.float32))
    elif problem == "shape":
        source = replace(source, snapshots=source.snapshots[:, :, :1])
    elif problem == "nan":
        source.snapshots[-1, 0, 0] = np.nan
    elif problem == "time_nan":
        source.times[-1] = np.nan
    elif problem == "irregular":
        source.times[-1] += .1
    elif problem == "reversed_time":
        source = replace(source, times=source.times[::-1])
    elif problem == "extra_split":
        source.plans["extra"] = source.plans["test"]
    elif problem == "missing_split":
        source.plans.pop("test")
    elif problem in {"overlap", "gap"}:
        plan = source.plans["validation"]
        source.plans["validation"] = replace(plan, start=plan.start + (1 if problem == "gap" else -1))
    elif problem == "uncovered":
        source.plans["test"] = replace(source.plans["test"], stop=39)
    elif problem == "stride":
        source.plans["test"] = replace(source.plans["test"], stride=2)
    else:
        source = replace(source, point_ids=("a", "a", "c"))
    with pytest.raises(ValueError):
        temporal_candidate_fingerprint(source)


def test_byte_and_window_budgets_without_large_allocations(monkeypatch):
    from dsnnml.training import temporal_candidate_identity as identity

    source = data()
    with monkeypatch.context() as patch:
        patch.setattr(identity, "MAX_TEMPORAL_BYTES", source.times.nbytes + source.snapshots.nbytes - 1)
        with pytest.raises(ValueError, match="byte"):
            temporal_candidate_fingerprint(source)
    monkeypatch.setattr(identity, "MAX_CANDIDATE_WINDOWS", 2)
    with pytest.raises(ValueError, match="window budget"):
        temporal_candidate_fingerprint(source)


def test_cancellation_propagates_without_modification():
    source = data()
    original = source.snapshots.copy()
    calls = []
    def cancel():
        calls.append(1)
        if len(calls) == 3:
            raise RuntimeError("cancelled fingerprint")
    with pytest.raises(RuntimeError, match="cancelled fingerprint"):
        temporal_candidate_fingerprint(source, check=cancel)
    assert np.array_equal(original, source.snapshots)


def test_hash_work_does_not_expand_overlapping_windows(monkeypatch):
    source = data(sequence=3)
    # Fingerprinting only consumes plan metadata/length; indexing would expand windows.
    monkeypatch.setattr(TemporalWindowPlan, "__getitem__", lambda *args: pytest.fail("materialized a window"))
    assert temporal_candidate_fingerprint(source)["training_sha256"]
