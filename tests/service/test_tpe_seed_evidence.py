"""Actual minimal CPU seed receipts; no HTTP, export or retry authorization."""

import hashlib

import pytest

from dsnnml.service.cnn_execution import _parameters, execute_cnn_field
from dsnnml.service.tpe_cnn_evidence import candidate_fingerprint
from dsnnml.service.tpe_seed_evidence import cnn_seed_completion, seed_search_identity
from dsnnml.training.tpe_replay import _encoded
from dsnnml.training.tpe_seed_observation import seeded_tpe_observation
from tests.service.test_cnn_resume import _context, _data
from tests.service.test_tpe_cnn_completion import forbid_training
from tests.training.test_tpe_seed_observation import setup


def prepared(tmp_path, *, seed=3, train=False):
    spec, history, policy = setup()
    plan = seeded_tpe_observation(spec, history, policy, [], epochs=1, max_reserved_epochs=8)
    identity = seed_search_identity("a" * 64, plan["identity"])
    context = _context(tmp_path / f"seed-{seed:010d}" / "trial-001", _data(tmp_path / "data.npz"),
                       parameters={"seed": seed, "epochs": 1, "channels": [2], **history[-1]["params"]})
    context.execution_fingerprint = candidate_fingerprint(identity, history[-1], _parameters(context))
    if train:
        execute_cnn_field(context, _selection_only=True)
    return spec, history, policy, context


def complete(tmp_path, spec, history, policy, context, rows=None):
    return cnn_seed_completion("a" * 64, spec, history, policy, rows or [], context, tmp_path,
                               epochs=1, max_reserved_epochs=8)


def test_two_real_seed_checkpoints_generate_one_aggregate(tmp_path, monkeypatch):
    spec, history, policy, first = prepared(tmp_path, train=True)
    _, _, _, second = prepared(tmp_path, seed=7, train=True)
    forbid_training(monkeypatch)
    one = complete(tmp_path, spec, history, policy, first)
    assert one["plan"]["event"] is None and one["plan"]["next_seed"] == 7
    assert one["observation"]["evidence_sha256"] == hashlib.sha256(_encoded(one["receipt"]).encode()).hexdigest()
    two = complete(tmp_path, spec, history, policy, second, [one["observation"]])
    assert two["plan"]["status"] == "completed" and two["plan"]["delivery_seed"] == 7
    assert two["plan"]["event"]["value"] == pytest.approx(
        (one["observation"]["value"] + two["observation"]["value"]) / 2)
    assert one["receipt"]["fingerprint"] != two["receipt"]["fingerprint"]
    with pytest.raises(ValueError, match="already complete"):
        complete(tmp_path, spec, history, policy, second, two["plan"]["observations"])
    assert not list(tmp_path.rglob("*.onnx"))


@pytest.mark.parametrize("change", ["seed", "epochs", "fingerprint", "missing"])
def test_wrong_or_missing_seed_rejected_without_training(tmp_path, monkeypatch, change):
    spec, history, policy, context = prepared(tmp_path)
    if change == "seed":
        context.payload["parameters"]["seed"] = 7
    elif change == "epochs":
        context.payload["parameters"]["epochs"] = 2
    elif change == "fingerprint":
        context.execution_fingerprint = "b" * 64
    forbid_training(monkeypatch)
    with pytest.raises(ValueError):
        complete(tmp_path, spec, history, policy, context)
