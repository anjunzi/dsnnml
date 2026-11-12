"""Small CPU registration checks; no public admission, GPU or capacity load."""

import json
from pathlib import Path

import pytest
import torch

from dsnnml.domain.cancellation import CancellationRequested
from dsnnml.service.cnn_temporal_publication import RECEIPT, publish_cnn_temporal_delivery
from tests.contracts.test_file_contracts import _validate
from tests.service.test_cnn_temporal_delivery import deliver, paths
from tests.service.test_cnn_temporal_source import files
from tests.service.test_cnn_temporal_source import source as source
from tests.service.test_cnn_temporal_source import trained_source as trained_source
from tests.service.test_cnn_temporal_stage import case as case
from tests.service.test_cnn_temporal_training import Interrupt


@pytest.fixture
def delivery(case, monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: pytest.fail("CPU-only registration"))
    manifest = deliver(case)
    monkeypatch.setattr(torch.optim.Adam, "step", lambda *a, **k: pytest.fail("registration trained"))
    return manifest


def publish(case, delivery, **kwargs):
    return publish_cnn_temporal_delivery(case["workspace"],
        expected_model_identity=delivery["model_identity"], **kwargs)


def test_real_materialization_standard_card_and_idempotency(case, delivery):
    original = paths(case, delivery)
    before = files(original["model.onnx"].parent)
    checkpoint = files(case["workspace"] / "cnn_temporal_training")
    output = publish(case, delivery)
    card = json.loads(output["base_card"].read_text(encoding="utf-8"))
    internal = json.loads(original["card.json"].read_text(encoding="utf-8"))
    schema = json.loads((Path(__file__).parents[2] / "contracts/model-card.schema.json").read_text(encoding="utf-8"))
    _validate(schema, card)
    assert set(schema["required"]) <= set(card)
    assert all(isinstance(card[key], dict) for key in ("normalization", "training", "evaluation", "physics", "artifacts"))
    assert card["num_params"] == internal["num_params"] > internal["trainable_params"] > 0
    assert card["normalization"]["embedded_in_onnx"]
    assert card["evaluation"] == internal["evaluation"]
    assert card["extra"]["model_identity"] == delivery["model_identity"]
    assert not card["extra"]["production_ready"]
    assert card["input_variables"] == case["parameters"]["input_variables"]
    assert card["output_variables"] == case["parameters"]["target_variables"]
    assert output["model"].read_bytes() == original["model.onnx"].read_bytes()
    assert not (case["workspace"] / "card.json").exists()
    assert publish(case, delivery) == output
    assert files(original["model.onnx"].parent) == before
    assert files(case["workspace"] / "cnn_temporal_training") == checkpoint
    # Root card belongs to later runner/acceptance finalization, not the receipt.
    (case["workspace"] / "card.json").write_text('{"model_contract": {}}', encoding="utf-8")
    assert publish(case, delivery) == output
    # Materialized model is not hardlinked to the source generation.
    output["model"].write_bytes(b"x" * output["model"].stat().st_size)
    assert files(original["model.onnx"].parent) == before
    with pytest.raises(ValueError, match="conflicts"):
        publish(case, delivery)


@pytest.mark.parametrize("fault", ["io", "commit", "cancel"])
def test_interrupted_registration_retries_without_training_or_source_mutation(case, delivery, monkeypatch, fault):
    import dsnnml.service.cnn_temporal_publication as module
    original = paths(case, delivery)
    before = files(original["model.onnx"].parent)
    with monkeypatch.context() as patch:
        kwargs = {}
        if fault == "cancel":
            kwargs["cancellation_token"] = Interrupt("cnn_temporal_before_publication_commit")
        else:
            link = module.os.link
            def broken(src, dst):
                if dst.name == (RECEIPT if fault == "commit" else "model.pt"):
                    raise OSError("disk failure")
                return link(src, dst)
            patch.setattr(module.os, "link", broken)
        with pytest.raises((OSError, CancellationRequested)):
            publish(case, delivery, **kwargs)
    assert not (case["workspace"] / RECEIPT).exists()
    assert not list(case["workspace"].rglob(".cnn-publication-*"))
    assert publish(case, delivery)["receipt"].exists()
    assert files(original["model.onnx"].parent) == before


@pytest.mark.parametrize("fault", ["missing", "receipt", "source", "identity"])
def test_committed_corruption_fails_closed_without_repair(case, delivery, fault):
    output = publish(case, delivery)
    if fault == "missing":
        output["report"].unlink()
    elif fault == "receipt":
        output["receipt"].write_bytes(b"x" * output["receipt"].stat().st_size)
    elif fault == "source":
        src = paths(case, delivery)["model.onnx"]
        src.write_bytes(b"x" * src.stat().st_size)
    else:
        delivery = dict(delivery, model_identity="0" * 64)
    before = files(case["workspace"])
    with pytest.raises(ValueError):
        publish(case, delivery)
    assert files(case["workspace"]) == before


def test_existing_conflict_preflight_writes_nothing(case, delivery):
    folder = case["workspace"] / "cnn_temporal"
    folder.mkdir()
    (folder / "report.json").write_bytes(b"another run")
    before = files(case["workspace"])
    with pytest.raises(ValueError, match="conflicts"):
        publish(case, delivery)
    assert files(case["workspace"]) == before


def test_missing_workspace_rejected_without_creation(tmp_path):
    target = tmp_path / "missing"
    with pytest.raises(ValueError, match="workspace"):
        publish_cnn_temporal_delivery(target, expected_model_identity="0" * 64)
    assert not target.exists()
