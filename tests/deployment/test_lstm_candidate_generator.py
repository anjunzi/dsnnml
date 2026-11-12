import hashlib
import json
import subprocess
import sys
from pathlib import Path

import pytest

from dsnnml.service.lstm_candidate_data import open_lstm_candidate_data
from dsnnml.service.schemas import IncrementalCandidateSubmit
from dsnnml.training.data import INPUT_VARIABLES, OUTPUT_VARIABLES
from dsnnml.training.parquet_data import ParquetDataConfig
from scripts.generate_minimal_lstm_dataset import generate


def test_generated_candidate_has_three_pinned_reproducible_trajectories(tmp_path):
    paths = generate(tmp_path, 27, 31, 6, include_candidate=True)
    request = IncrementalCandidateSubmit(**json.loads(paths["candidate_request"].read_text(encoding="utf-8"))).model_dump()
    config = ParquetDataConfig("not-used", seq_len=4, stride=4, batch_size=4,
                               input_variables=list(INPUT_VARIABLES), output_variables=list(OUTPUT_VARIABLES))
    fingerprints, checksums = [], []
    for ref in (request["artifact"], *request["assessment"].values()):
        with open_lstm_candidate_data(ref, config) as (_, loaders, fingerprint):
            assert [len(loader.dataset) for loader in loaders] == [4, 1, 1]
            fingerprints.append(fingerprint["sha256"])
        checksums.append(ref["checksum"])
        assert ref["metadata"]["synthetic"] and not ref["metadata"]["source_independence_verified"]
    assert len(set(fingerprints)) == len(set(checksums)) == 3
    before = {key: hashlib.sha256(path.read_bytes()).hexdigest() for key, path in paths.items()}
    repeated = generate(tmp_path, 27, 31, 6, include_candidate=True)
    assert before == {key: hashlib.sha256(path.read_bytes()).hexdigest() for key, path in repeated.items()}


def test_generator_standalone_cli_emits_valid_candidate_request(tmp_path):
    root = Path(__file__).resolve().parents[2]
    result = subprocess.run([sys.executable, str(root / "scripts/generate_minimal_lstm_dataset.py"),
                             "--output-dir", str(tmp_path), "--include-candidate"],
                            cwd=root, capture_output=True, timeout=45, check=False)
    assert result.returncode == 0, result.stderr.decode(errors="replace")
    request = json.loads((tmp_path / "candidate_request.local.json").read_text(encoding="utf-8"))
    assert IncrementalCandidateSubmit(**request).epochs == 2
    assert b"candidate_request=" in result.stdout


@pytest.mark.parametrize("change", [
    {"rows": 27.0}, {"rows": "27"}, {"segments": True}, {"segments": 1.5},
    {"seed": True}, {"seed": 2**64}, {"seed": -(2**63)-1}, {"include_candidate": 1},
])
def test_invalid_generator_parameters_do_not_touch_output(tmp_path, change):
    params = {"rows": 27, "seed": 31, "segments": 6, "include_candidate": True}
    params.update(change)
    target = tmp_path / "new"
    with pytest.raises(ValueError):
        generate(target, **params)
    assert not target.exists()
    target.mkdir()
    preserved = target / "lstm_training_minimal.parquet"
    preserved.write_bytes(b"existing user data")
    with pytest.raises(ValueError):
        generate(target, **params)
    assert preserved.read_bytes() == b"existing user data"
