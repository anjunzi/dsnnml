"""Maintainer-only synthetic S3/LSTM CPU acceptance; not a production HTTP API.

Uses an existing versioned test bucket and explicitly supplied profile. Never
creates infrastructure, changes existing jobs, or qualifies remote recovery.
"""

import hashlib
import json
import time
from pathlib import Path

import onnx  # Preserve the qualified Windows native import order before pandas.
from fastapi.testclient import TestClient

from dsnnml.domain.artifacts import ArtifactRef
from dsnnml.service.app import create_app
from dsnnml.service.s3_artifact_store import S3RemoteArtifactStore, S3StorageProfile
from dsnnml.service.s3_dataset_materializer import S3DatasetMaterializer

ROOT = Path(__file__).resolve().parents[1]


def run_minimal_lstm(store, root, *, object_prefix, bucket):
    """One fresh synthetic run; publication retries below never submit again."""
    root.mkdir()
    sample = ROOT / "sample_data/minimal_lstm_blackbox"
    source = sample / "lstm_training_minimal.parquet"
    checksum = "sha256:" + hashlib.sha256(source.read_bytes()).hexdigest()
    source_uri = store.publish_file(source, f"s3://{bucket}/{object_prefix}/input.parquet", checksum=checksum)
    request = json.loads((sample / "production_order.local.json").read_text(encoding="utf-8"))
    source_ref = ArtifactRef.from_value({
        **request["data_bindings"]["network.training_data"], "uri": source_uri, "checksum": checksum,
    })
    materialized = S3DatasetMaterializer(root / "materialized", store=store).materialize(
        source_ref, size_bytes=source.stat().st_size,
    )
    source_identity = {"uri": source_uri, "checksum": checksum, "size_bytes": source.stat().st_size}
    (root / "source-input.json").write_text(json.dumps(source_identity, sort_keys=True), encoding="utf-8")
    request["data_bindings"]["network.training_data"] = materialized.local.to_dict()
    request["recipe_snapshot"]["nodes"][0]["parameters"]["epochs"] = 1
    request["idempotency_key"] = "s3-minimal-cpu-acceptance"
    jobs = root / "jobs"
    with TestClient(create_app(jobs_dir=jobs)) as api:
        preflight = api.post("/production-orders/validate", json=request)
        assert preflight.status_code == 200, preflight.text
        assert preflight.json()["valid"], preflight.text
        response = api.post("/production-orders", json=request)
        assert response.status_code == 202, response.text
        job = response.json()["job_id"]
        deadline = time.monotonic() + 120
        while time.monotonic() < deadline:
            result = api.get(f"/jobs/{job}").json()
            if result["status"] in ("succeeded", "failed", "canceled"):
                break
            time.sleep(.1)
        assert result["status"] == "succeeded", result.get("error")
        stages = api.get(f"/jobs/{job}/stages").json()
        model = api.get(f"/jobs/{job}/model")
        assert model.status_code == 200, model.text
        onnx.checker.check_model(model.content)
        # Manifest inputs come only from this owned successful synthetic Run.
        native = Path(result["summary"]["native_snapshot"])
        exported = Path(result["summary"]["onnx_step_model"])
        stage_integrity = stages[0]["artifact_integrity"]
        assert stage_integrity["native_snapshot"]["sha256"] == hashlib.sha256(native.read_bytes()).hexdigest()
        assert model.content == exported.read_bytes()
        order_path = jobs / job / "order.json"
        order_checksum = "sha256:" + hashlib.sha256(order_path.read_bytes()).hexdigest()
        args = dict(
            local_root=root,
            files={"native_snapshot": native, "onnx": exported, "model_card": jobs / job / "card.json",
                   "production_order": order_path, "source_input": root / "source-input.json"},
            destination_uri=f"s3://{bucket}/{object_prefix}/delivery/manifest.json",
            source_run_id=job, order_checksum=order_checksum,
        )
        receipt = store.publish_manifest(**args)
        assert store.publish_manifest(**args) == receipt
        # Reconstruct the materializer and local request from the original
        # object identity; repeated preparation must not create another Run.
        reused = S3DatasetMaterializer(root / "materialized", store=store).materialize(
            source_ref, size_bytes=source.stat().st_size,
        )
        assert reused == materialized
        request["data_bindings"]["network.training_data"] = reused.local.to_dict()
        again = api.post("/production-orders", json=request).json()
        assert again["job_id"] == job and again["idempotent_replay"]
        with store.open_reader(receipt["uri"]) as reader:
            manifest = json.loads(reader.read())
        for entry in manifest["objects"].values():
            with store.open_reader(entry["uri"]) as reader:
                payload = reader.read()
            assert len(payload) == entry["size_bytes"]
            assert "sha256:" + hashlib.sha256(payload).hexdigest() == entry["checksum"]
        return {"job_id": job, "source_input": source_identity, "manifest": receipt,
                "existing_http_local_order": True, "direct_s3_http_input": False,
                "persistent_materialization_reused": True, "rematerialized_order_idempotent_replay": True,
                "materialization_mapping": {"path": str(materialized.mapping_path),
                    "checksum": "sha256:" + hashlib.sha256(materialized.mapping_path.read_bytes()).hexdigest()},
                "training_epochs": 1, "remote_restore_qualified": False}


def main():
    import argparse
    import os

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path, help="New evidence directory; never overwrites")
    parser.add_argument("--prefix", required=True, help="Unique reviewed test-bucket prefix, without final slash")
    parser.add_argument("--run-minimal-cpu", required=True, action="store_true")
    args = parser.parse_args()
    config = json.loads(args.profile.read_text(encoding="utf-8"))
    for field in ("read_prefixes", "write_prefixes"):
        config[field] = tuple(config.get(field, []))
    profile = S3StorageProfile(**config)
    if args.output.exists():
        raise ValueError("evidence directory already exists; choose a new one")
    with S3RemoteArtifactStore.connect(
        profile, access_key=os.environ["DSNNML_S3_ACCESS_KEY"],
        secret_key=os.environ["DSNNML_S3_SECRET_KEY"], session_token=os.environ.get("DSNNML_S3_SESSION_TOKEN"),
    ) as store:
        result = run_minimal_lstm(store, args.output.resolve(), object_prefix=args.prefix, bucket=profile.bucket)
    result.update(scope="maintainer_materialization_existing_local_order_http", production_approved=False,
                  storage_service_identity="must_be_recorded_independently", real_s3_qualification=False)
    with (args.output / "acceptance.json").open("x", encoding="utf-8") as stream:
        json.dump(result, stream, ensure_ascii=False, indent=2)
        stream.write("\n")
    print("Minimal S3/LSTM acceptance completed; see new evidence directory. Not production qualification.")


if __name__ == "__main__":
    main()
