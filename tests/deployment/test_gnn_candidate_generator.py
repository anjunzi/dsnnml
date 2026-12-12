import json
import subprocess
import sys
from pathlib import Path

import pytest

from dsnnml.domain.gnn_incremental import field_candidate_nodes
from dsnnml.domain.model_graph import ModelGraph
from dsnnml.service.gnn_candidate_data import open_gnn_candidate_data
from dsnnml.service.schemas import IncrementalCandidateSubmit
from scripts.generate_minimal_field_dataset import generate


def test_generator_preserves_pinn_example_and_pins_new_candidate_data(tmp_path):
    paths = generate(tmp_path, 12, 23, .01, include_candidate=True)
    ordinary = json.loads(paths["request"].read_text(encoding="utf-8"))
    parent = json.loads(paths["candidate_parent_request"].read_text(encoding="utf-8"))
    assert ordinary["idempotency_key"].startswith("minimal-field-chain-contract-v1-")
    assert len(ordinary["data_bindings"]) == 2
    assert all(ref["metadata"]["contract_id"] == "annulus-field-pairs-v1"
               for ref in ordinary["data_bindings"].values())
    assert any(node["component"] == "PINNConstraint" for node in ordinary["recipe_snapshot"]["nodes"])
    _, network, _ = field_candidate_nodes(ModelGraph.from_dict(parent["recipe_snapshot"]))
    assert "batch_size" not in network.parameters and "seed" not in network.parameters
    body = IncrementalCandidateSubmit(**json.loads(paths["candidate_request"].read_text(encoding="utf-8"))).model_dump()
    fingerprints = []
    for ref in (body["artifact"], *body["assessment"].values()):
        with open_gnn_candidate_data(ref, network.parameters) as (_, data, identity):
            assert [len(data.train), len(data.validation), len(data.holdout)] == [8, 1, 3]
            fingerprints.append(identity["training_sha256"])
        assert ref["metadata"]["synthetic"] and not ref["metadata"]["source_independence_verified"]
    assert len(set(fingerprints)) == 3
    before = {key: path.read_bytes() for key, path in paths.items()}
    repeat = generate(tmp_path, 12, 23, .01, include_candidate=True)
    assert before == {key: path.read_bytes() for key, path in repeat.items()}


def test_candidate_generator_cli(tmp_path):
    root = Path(__file__).resolve().parents[2]
    result = subprocess.run([sys.executable, str(root / "scripts/generate_minimal_field_dataset.py"),
                             "--output-dir", str(tmp_path), "--include-candidate"],
                            cwd=root, capture_output=True, timeout=45, check=False)
    assert result.returncode == 0, result.stderr.decode(errors="replace")
    assert b"candidate_parent_request=" in result.stdout and b"candidate_request=" in result.stdout
    assert (tmp_path / "candidate_parent.local.json").is_file()


@pytest.mark.parametrize("change", [
    {"samples": 12.0}, {"samples": "12"}, {"noise": float("nan")},
    {"noise": float("inf")}, {"noise": True}, {"noise": "0.01"},
    {"seed": True}, {"seed": 2**64-3}, {"seed": -(2**63)-1}, {"include_candidate": 1},
])
def test_invalid_generator_parameters_do_not_touch_output(tmp_path, change):
    params = {"samples": 12, "seed": 23, "noise": .01, "include_candidate": True}
    params.update(change)
    target = tmp_path / "new"
    with pytest.raises(ValueError):
        generate(target, **params)
    assert not target.exists()
    target.mkdir()
    preserved = target / "field_training_minimal.npz"
    preserved.write_bytes(b"existing user data")
    with pytest.raises(ValueError):
        generate(target, **params)
    assert preserved.read_bytes() == b"existing user data"
