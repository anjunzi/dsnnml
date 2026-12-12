import hashlib
import json

import numpy as np
import pytest

from scripts.prepare_swat_benchmark import prepare, synthetic_fixture


def test_fixed_window_contract_and_immutable_binding(tmp_path):
    normal, evaluation, plan = synthetic_fixture(tmp_path / "raw")
    output = tmp_path / "prepared"
    request = prepare(normal, evaluation, plan, output)
    body = json.loads(request.read_bytes())
    data = output / "anomaly_windows.npz"
    artifact = body["data_bindings"]["detector.training_data"]
    assert artifact["checksum"] == "sha256:" + hashlib.sha256(data.read_bytes()).hexdigest()
    assert artifact["metadata"]["synthetic"] is True
    with np.load(data, allow_pickle=False) as archive:
        assert archive["train_windows"].shape == (16, 8, 3)
        assert archive["calibration_windows"].shape == (8, 8, 3)
        assert archive["test_windows"].shape == (8, 8, 3)
        assert archive["test_labels"].tolist() == [0, 1] * 4
    manifest = json.loads((output / "benchmark_manifest.json").read_bytes())
    assert manifest["source_plan"] == plan
    assert manifest["source_provenance_verified"] is False
    with pytest.raises(FileExistsError):
        prepare(normal, evaluation, plan, output)


@pytest.mark.parametrize("fault, message", [
    ("digest", "SHA-256"), ("range", "overlap"), ("sensor", "columns"),
    ("gap", "non-contiguous"), ("normal_label", "only normal"),
    ("time_overlap", "timestamps overlap"), ("single_class", "both normal"),
])
def test_invalid_source_never_materializes_an_order(tmp_path, fault, message):
    normal, evaluation, plan = synthetic_fixture(tmp_path / "raw")
    if fault == "digest":
        plan["normal_sha256"] = "0" * 64
    elif fault == "range":
        plan["ranges"]["calibration"] = [120, 184]
    elif fault == "sensor":
        plan["sensors"].reverse()
    else:
        path = evaluation if fault in {"time_overlap", "single_class"} else normal
        lines = path.read_text(encoding="utf-8").splitlines()
        if fault == "gap":
            lines[2] = "9999," + lines[2].split(",", 1)[1]
        elif fault == "normal_label":
            lines[1] = lines[1][:-1] + "1"
        elif fault == "time_overlap":
            lines[1:] = [f"{1100 + i}," + line.split(",", 1)[1] for i, line in enumerate(lines[1:])]
        else:
            lines[1:] = [line[:-1] + "0" for line in lines[1:]]
        path.write_text("\n".join(lines) + "\n", encoding="utf-8")
        plan[("evaluation" if path == evaluation else "normal") + "_sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
    output = tmp_path / "prepared"
    with pytest.raises(ValueError, match=message):
        prepare(normal, evaluation, plan, output)
    assert not output.exists()
