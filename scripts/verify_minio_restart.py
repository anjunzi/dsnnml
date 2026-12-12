"""Restart only the owned MinIO sandbox; re-read exact synthetic versions.

This is storage persistence acceptance, NOT an algorithm process-stop proof.
"""

import argparse
import hashlib
import json
import subprocess
import time
from pathlib import Path

from dsnnml.service.s3_artifact_store import S3RemoteArtifactStore, S3StorageProfile

CONTAINER = "dsnnml-minio-acceptance-20261123"
VOLUME = "dsnnml-minio-acceptance-data-20261123"


def inspect_owned(expected_image):
    result = subprocess.run(["docker", "inspect", CONTAINER], check=True, capture_output=True, text=True, timeout=15)
    value = json.loads(result.stdout)[0]
    if (value["Image"] != expected_image or value["Config"]["Labels"].get("dsnnml.purpose") != "isolated-synthetic-minio-acceptance-not-production"
            or not any(m.get("Name") == VOLUME and m["Destination"] == "/data" for m in value["Mounts"])):
        raise ValueError("sandbox identity or volume differs; refusing restart")
    return {"id": value["Id"], "image": value["Image"], "started_at": value["State"]["StartedAt"],
            "status": value["State"]["Status"], "ports": value["NetworkSettings"]["Ports"]}


def verify(*, config_root, sdk_root, lstm_root, output, expected_image):
    output.mkdir()
    before = inspect_owned(expected_image)
    if before["status"] != "running":
        raise ValueError("owned sandbox must be running before restart acceptance")
    report = {"scope": "real_minio_restart_retained_versions", "before": before, "status": "failed",
              "production_approved": False, "algorithm_stop_proof": False, "checks": []}
    try:
        subprocess.run(["docker", "restart", "--time", "10", CONTAINER], check=True, capture_output=True, timeout=30)
        after = inspect_owned(expected_image)
        assert before["id"] == after["id"] and before["started_at"] != after["started_at"]
        report["after"] = after
        raw = json.loads((sdk_root / "algorithm-profile.json").read_text(encoding="utf-8"))
        credentials = json.loads((config_root / "secrets" / (raw["bucket"] + "-writer.json")).read_text(encoding="utf-8"))
        for field in ("read_prefixes", "write_prefixes"):
            raw[field] = tuple(raw[field])
        original = json.loads((sdk_root / "acceptance.json").read_text(encoding="utf-8"))
        lstm = json.loads((lstm_root / "acceptance.json").read_text(encoding="utf-8"))
        with S3RemoteArtifactStore.connect(S3StorageProfile(**raw), access_key=credentials["AccessKeyId"],
                secret_key=credentials["SecretAccessKey"], session_token=credentials["SessionToken"]) as store:
            deadline = time.monotonic() + 30
            while True:
                try:
                    with store.open_reader(original["original_version_uri"]) as reader:
                        assert reader.read() == b"old"
                    break
                except Exception:
                    if time.monotonic() >= deadline:
                        raise
                    time.sleep(.5)
            report["checks"].append("original_version_survived_container_restart")

            def read(ref):
                with store.open_reader(ref["uri"]) as reader:
                    payload = reader.read()
                assert len(payload) == ref["size_bytes"]
                assert "sha256:" + hashlib.sha256(payload).hexdigest() == ref["checksum"]
                return payload

            manifest = json.loads(read(lstm["manifest"]))
            assert manifest["source_run_id"] == lstm["job_id"]
            assert manifest["objects"]["production_order"]["checksum"] == manifest["order_checksum"]
            for ref in manifest["objects"].values():
                read(ref)
            read(lstm["source_input"])
            report["checks"].extend(["manifest_and_all_five_roles_retained", "original_lstm_input_retained",
                                     "exact_size_sha256_and_run_binding_rechecked_no_training"])
        report["status"] = "passed"
    finally:
        with (output / "acceptance.json").open("x", encoding="utf-8") as stream:
            json.dump(report, stream, ensure_ascii=False, indent=2)
            stream.write("\n")
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("config", "sdk", "lstm", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--expected-image", required=True)
    args = parser.parse_args()
    result = verify(config_root=args.config.resolve(), sdk_root=args.sdk.resolve(), lstm_root=args.lstm.resolve(),
                    output=args.output.resolve(), expected_image=args.expected_image)
    print(json.dumps({"status": result["status"], "checks": result["checks"]}))


if __name__ == "__main__":
    main()
