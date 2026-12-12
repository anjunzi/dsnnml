"""Final source reads must not publish across a changed maintenance boundary."""
import hashlib
from pathlib import Path

import pyarrow as pa
from fastapi.testclient import TestClient

from dsnnml.service.app import create_app
from tests.service.test_cnn_temporal_source import trained_source as trained_source
from tests.service.test_coverage_parquet import request


def test_benchmark_final_order_read_refuses_changed_storage(trained_source, tmp_path, monkeypatch):
    source = trained_source
    model = source / "onnx" / "blackbox_step.onnx"
    original = model.read_bytes()
    columns = [f"x{i}" for i in range(24)]
    artifact = request(tmp_path, pa.table({**{c: [0., .5, 1.] for c in columns},
                                         "target": [0., 1., 2.]}))["artifact"]
    body = dict(model_sha256=hashlib.sha256(original).hexdigest(), artifact=artifact,
        input_columns=columns, target_column="target", row_start=0, row_stop=3,
        case=dict(name="synthetic", metrics=[dict(name="rmse", threshold=1000000)],
                  input_names=columns, input_units=["1"] * 24, output_index=0,
                  output_name="output0", output_unit="1"))
    original_open = Path.open
    reads = []

    def observe(path, *args, **kwargs):
        mode = args[0] if args else kwargs.get("mode", "r")
        if path == source / "order.json" and mode == "rb":
            reads.append(1)
            # Final authority read after the model worker and shared reader.
            if len(reads) == 6:
                with original_open(source / ".maintainer-store.json", "x") as stream:
                    stream.write('{"contract":"unverifiable-synthetic-storage"}')
        return original_open(path, *args, **kwargs)

    with TestClient(create_app(jobs_dir=source.parent)) as api:
        url = f"/benchmark/sources/{source.name}"
        normal = api.post(url + "/evaluate", json=body)
        assert normal.status_code == 200, normal.text
        before = api.get("/jobs").json()
        with monkeypatch.context() as files:
            files.setattr(Path, "open", observe)
            rejected = api.post(url + "/reports", json=body)
        assert len(reads) == 6
        assert rejected.status_code == 409, rejected.text
        assert rejected.json()["error"]["code"] == "BENCHMARK_SOURCE_INVALID"
        assert "report_id" not in rejected.json()
        assert api.get("/jobs").json() == before
    assert model.read_bytes() == original
