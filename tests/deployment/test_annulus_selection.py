"""Validation-only ranking and holdout isolation without dispatching training."""

import pytest

from scripts.run_annulus_field_benchmark import reference_arrays, write_json
from scripts.run_annulus_selection import (
    EVALUATION_ROWS,
    EVALUATION_SEED,
    SAMPLES,
    SELECTION_SEED,
    ensure_disjoint,
    load_selection,
    policy,
    rank,
    sha,
)


def candidates():
    return {
        "lr-003": dict(best_val_loss=.2, best_epoch=3, learning_rate=.003, job_id="a" * 12),
        "lr-010": dict(best_val_loss=.3, best_epoch=6, learning_rate=.01, job_id="b" * 12),
    }


def test_ranking_ignores_any_holdout_scores_and_breaks_ties_by_id():
    rows = candidates()
    rows["lr-003"]["holdout_mae"] = 999
    rows["lr-010"]["holdout_mae"] = 0
    assert rank(rows) == "lr-003"
    rows["lr-010"]["best_val_loss"] = .2
    assert rank(dict(reversed(list(rows.items())))) == "lr-003"
    assert policy()["historical_selection_input_used"] is False


@pytest.mark.parametrize("bad", [float("nan"), float("inf"), -1, True])
def test_rank_rejects_invalid_or_incomplete_validation_evidence(bad):
    rows = candidates()
    rows["lr-010"]["best_val_loss"] = bad
    with pytest.raises(ValueError, match="invalid validation"):
        rank(rows)
    rows.pop("lr-010")
    with pytest.raises(ValueError, match="all preregistered"):
        rank(rows)


def test_independent_working_set_disjoint_from_history_and_candidate_rows():
    external, _ = reference_arrays(EVALUATION_ROWS, EVALUATION_SEED)
    new, _ = reference_arrays(SAMPLES, SELECTION_SEED)
    old, _ = reference_arrays(512, 31)
    assert len(external) == EVALUATION_ROWS
    ensure_disjoint(external, new, old)
    with pytest.raises(ValueError, match="not disjoint"):
        ensure_disjoint(external, external[:1])


@pytest.mark.parametrize("fault", ["none", "winner", "protocol", "model", "pod", "data"])
def test_only_original_frozen_selection_artifacts_are_read(tmp_path, fault):
    candidates_by_id = candidates()
    protocol = tmp_path / "protocol.json"
    write_json(protocol, policy())
    paths = {
        "data": tmp_path / "selection/annulus_reference.npz",
        "model": tmp_path / "selected.onnx",
        "pod": tmp_path / "runs" / ("a" * 12) / "checkpoints/pod-pod.pt",
    }
    for name, path in paths.items():
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(name.encode())
    write_json(tmp_path / "selection_report.json", dict(
        protocol_sha256=sha(protocol.read_bytes()), selected="lr-010" if fault == "winner" else "lr-003",
        candidates=candidates_by_id, selection_npz_sha256=sha(b"data"),
        selected_onnx_sha256=sha(b"model"), selected_pod_sha256=sha(b"pod"),
    ))
    if fault in paths:
        paths[fault].write_bytes(b"changed")
    if fault == "protocol":
        protocol.write_bytes(protocol.read_bytes() + b"\n")
    if fault == "none":
        report, _, data, model, pod = load_selection(tmp_path)
        assert report["selected"] == "lr-003" and (data, model, pod) == (b"data", b"model", b"pod")
    else:
        with pytest.raises(ValueError, match="frozen validation policy|artifact checksum mismatch"):
            load_selection(tmp_path)
    assert not (tmp_path / "evaluation").exists()
