import json
import subprocess
import sys
from pathlib import Path

import pytest

from dsnnml.service.anomaly_candidate_data import open_anomaly_candidate_data
from dsnnml.service.schemas import IncrementalCandidateSubmit
from scripts.generate_minimal_anomaly_dataset import generate


def test_candidate_generator_pins_independent_reproducible_windows(tmp_path):
    paths = generate(tmp_path, 42, include_candidate=True)
    body = IncrementalCandidateSubmit(**json.loads(paths["candidate_request"].read_text(encoding="utf-8"))).model_dump()
    parameters = json.loads(paths["request"].read_text(encoding="utf-8"))["recipe_snapshot"]["nodes"][0]["parameters"]
    identities = []
    for ref in (body["artifact"], *body["assessment"].values()):
        with open_anomaly_candidate_data(ref, parameters) as (_, data, identity):
            assert [len(data.train_windows), len(data.calibration_windows), len(data.test_windows)] == [16, 8, 8]
            identities.append(identity["training_sha256"])
        assert ref["metadata"]["synthetic"] and not ref["metadata"]["source_independence_verified"]
    assert len(set(identities)) == 3
    before = {key: path.read_bytes() for key, path in paths.items() if key != "validation"}
    report = json.loads(paths["validation"].read_text(encoding="utf-8"))
    assert report.pop("validated_at")
    repeated = generate(tmp_path, 42, include_candidate=True)
    assert before == {key: path.read_bytes() for key, path in repeated.items() if key != "validation"}
    new_report = json.loads(repeated["validation"].read_text(encoding="utf-8"))
    assert new_report.pop("validated_at")
    assert report == new_report


def test_candidate_generator_cli(tmp_path):
    root = Path(__file__).resolve().parents[2]
    result = subprocess.run([sys.executable, str(root / "scripts/generate_minimal_anomaly_dataset.py"),
                             "--output-dir", str(tmp_path), "--include-candidate"],
                            cwd=root, capture_output=True, timeout=45, check=False)
    assert result.returncode == 0, result.stderr.decode(errors="replace")
    body = json.loads((tmp_path / "candidate_request.local.json").read_text(encoding="utf-8"))
    assert IncrementalCandidateSubmit(**body).epochs == 2
    assert b"candidate_request=" in result.stdout


@pytest.mark.parametrize("kwargs", [{"seed": -1}, {"seed": True}, {"seed": 1.5},
                                    {"seed": "42"}, {"include_candidate": 1}])
def test_invalid_parameters_preserve_output(tmp_path, kwargs):
    target = tmp_path / "new"
    with pytest.raises(ValueError):
        generate(target, **kwargs)
    assert not target.exists()
    target.mkdir()
    original = target / "anomaly_windows_minimal.npz"
    original.write_bytes(b"preserved")
    with pytest.raises(ValueError):
        generate(target, **kwargs)
    assert original.read_bytes() == b"preserved"
