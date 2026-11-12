"""Validate a checkpoint wheel from a separate installation, without source imports.

Run with the deployment Python. Existing dependencies may come from its environment;
this is package-content and API verification, not an offline dependency bootstrap.
"""

import argparse
import hashlib
import importlib.util
import json
import os
import sys
import tempfile
import time
import zipfile
from pathlib import Path
from urllib.parse import unquote, urlparse


def wait(client, job, expected="succeeded"):
    deadline = time.monotonic() + 180
    while time.monotonic() < deadline:
        response = client.get("/jobs/" + job)
        response.raise_for_status()
        status = response.json()
        if status["status"] in {"succeeded", "failed", "canceled"}:
            if status["status"] != expected:
                raise RuntimeError(str(status))
            return status
        time.sleep(.1)
    raise TimeoutError(job)


def verify_hpo_retry(client, body, root):
    """A real isolated worker retry, with a service-repository commit fault."""
    from dsnnml.service.order_repository import ProductionOrderRepository

    request = json.loads(json.dumps(body))
    request["requested_delivery_format"] = "onnx"
    request["recipe_snapshot"]["nodes"][0]["parameters"].update(epochs=2, hpo={
        "search_space": {"lr": [.001, .003]}, "max_trials": 2, "timeout_seconds": 120, "seed": 9})
    original = ProductionOrderRepository.upsert_run
    failures = []

    def fail_commit(repository, info):
        if info["status"] == "succeeded" and not failures:
            failures.append(True)
            raise OSError("installed HPO final commit fault")
        return original(repository, info)

    ProductionOrderRepository.upsert_run = fail_commit
    try:
        response = client.post("/production-orders", json=request)
        response.raise_for_status()
        first = response.json()["job_id"]
        wait(client, first, expected="failed")
        if not failures:
            raise ValueError("HPO source did not reach injected commit failure")
    finally:
        ProductionOrderRepository.upsert_run = original
    if client.get("/jobs/" + first + "/model").status_code != 409:
        raise ValueError("failed HPO source was downloadable")
    source_pointer = next((root / "jobs" / first / "hpo").glob("*/search-state.json"))
    before = source_pointer.read_bytes()
    response = client.post("/jobs/" + first + "/retry", json={"reason": "installed HPO recovery"})
    response.raise_for_status()
    second = response.json()["job_id"]
    status = wait(client, second)
    summary = status["summary"]
    if (summary["resumed_trials"] != 2 or summary["resume_source_job_id"] != first
            or summary["search_budget"]["reserved_epochs"] != 4 or source_pointer.read_bytes() != before):
        raise ValueError("installed HPO recovery isolation/budget mismatch")
    card = client.get("/jobs/" + second + "/card").json()
    if card["job_id"] != second or card["training"]["resumed_trials"] != 2:
        raise ValueError("installed HPO model card identity mismatch")
    client.get("/jobs/" + second + "/model").raise_for_status()
    return {"component": "cnn_hpo_retry", "job_id": second, "source_job_id": first,
            "resumed_trials": summary["resumed_trials"], "search_budget": summary["search_budget"]}


def verify_fmu_recovery(*, component, source_job, stages, source_summary, summary,
                        episodes, source_model, model, source_fmu, fmu):
    """Check the runtime's distinct recovery contracts, not ZIP reproducibility."""
    if model != source_model:
        raise ValueError("installed FMU recovery changed the completed model")
    if component == "SACAgent":
        if (not stages or stages[0].get("cache_hit_count") != 0
                or stages[0].get("cache_reusable") is not False
                or summary.get("resumed_from_episode") != episodes
                or summary["history"] != source_summary["history"]
                or summary["updates"] != source_summary["updates"]
                or summary.get("fmu_package", {}).get("native_load_and_steps") != "passed"):
            raise ValueError("installed SAC full episode recovery failed")
        return "episode_state"
    if (not stages or fmu != source_fmu or stages[0].get("cache_hit_count") != 1
            or (stages[0].get("cache_origin") or {}).get("source_job_id") != source_job):
        raise ValueError("installed FMU lineage reuse failed")
    return "stage_cache"


def load_partial_verifier():
    """Load only our sibling helper, including under Python -I isolation."""
    path = Path(__file__).resolve().with_name("verify_hpo_partial.py")
    spec = importlib.util.spec_from_file_location("_installed_hpo_partial", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.verify


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--installed", type=Path, required=True)
    parser.add_argument("--wheel", type=Path, required=True)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--fmu", action="store_true")
    args = parser.parse_args()
    installed, source = args.installed.resolve(), args.source.resolve()
    sys.path[:] = [str(installed)] + [p for p in sys.path if p and Path(p).resolve() != source]
    os.environ["PYTHONPATH"] = str(installed)
    import numpy as np
    import onnx
    from fastapi.testclient import TestClient

    import dsnnml
    from dsnnml.domain.artifacts import ArtifactRef
    from dsnnml.service.app import create_app
    from dsnnml.service.order_repository import ProductionOrderRepository

    Path(dsnnml.__file__).resolve().relative_to(installed)
    report = {"status": "failed", "python": sys.version, "package": dsnnml.__file__,
              "version": dsnnml.__version__, "production_approved": False, "runs": []}
    try:
        with zipfile.ZipFile(args.wheel) as wheel:
            files = [n for n in wheel.namelist() if n.startswith("dsnnml/") and not n.endswith("/")]
            if "dsnnml/fmu/stateless_template.txt" not in files:
                raise ValueError("FMU runtime template missing from wheel")
            for name in files:
                if wheel.read(name) != (source / name).read_bytes() or wheel.read(name) != (installed / name).read_bytes():
                    raise ValueError("wheel/source/installation content mismatch: " + name)
            report["matched_package_files"] = len(files)
        report["wheel_sha256"] = hashlib.sha256(args.wheel.read_bytes()).hexdigest()
        with tempfile.TemporaryDirectory(prefix="dsnnml-installed-") as temporary:
            root = Path(temporary)
            with TestClient(create_app(jobs_dir=root / "jobs")) as client:
                for group in ("minimal_joint_temporal", "minimal_sac_simulation", "minimal_cnn_field"):
                    body = json.loads((source / "sample_data" / group / "production_order.local.json").read_text(encoding="utf-8"))
                    body.pop("idempotency_key", None)
                    for binding in body["data_bindings"].values():
                        filename = Path(unquote(urlparse(binding["uri"]).path)).name
                        binding["uri"] = (source / "sample_data" / group / filename).as_uri()
                    body["device"] = "cpu"
                    body["requested_delivery_format"] = "fmu" if args.fmu else "onnx"
                    original_upsert = ProductionOrderRepository.upsert_run
                    failures = []

                    def fail_final_commit(repository, info):
                        if info["status"] == "succeeded" and not failures:
                            failures.append(True)
                            raise OSError("installed FMU lineage smoke final commit fault")
                        return original_upsert(repository, info)

                    if args.fmu:
                        ProductionOrderRepository.upsert_run = fail_final_commit
                    source_job = None
                    recovery_mode = None
                    try:
                        response = client.post("/production-orders", json=body)
                        response.raise_for_status()
                        job = response.json()["job_id"]
                        if args.fmu:
                            failed_status = wait(client, job, expected="failed")
                            if not failures:
                                raise ValueError("FMU source did not reach injected final commit failure")
                    finally:
                        if args.fmu:
                            ProductionOrderRepository.upsert_run = original_upsert
                    if args.fmu:
                        if client.get("/jobs/" + job + "/fmu").status_code != 409:
                            raise ValueError("failed source FMU was downloadable")
                        source_job = job
                        source_fmu = (root / "jobs" / job / "fmu/model.fmu").read_bytes()
                        source_model = (root / "jobs" / job / "onnx/blackbox_step.onnx").read_bytes()
                        response = client.post("/jobs/" + job + "/retry", json={"reason": "installed lineage validation"})
                        response.raise_for_status()
                        job = response.json()["job_id"]
                    status = wait(client, job)
                    model = client.get("/jobs/" + job + "/model")
                    model.raise_for_status()
                    onnx.checker.check_model(onnx.load_from_string(model.content))
                    if args.fmu:
                        delivered = client.get("/jobs/" + job + "/fmu")
                        delivered.raise_for_status()
                        stages = client.get("/jobs/" + job + "/stages").json()
                        node = body["recipe_snapshot"]["nodes"][0]
                        recovery_mode = verify_fmu_recovery(
                            component=node["component"], source_job=source_job, stages=stages,
                            source_summary=failed_status["summary"], summary=status["summary"],
                            episodes=node["parameters"].get("episodes"),
                            source_model=source_model, model=model.content,
                            source_fmu=source_fmu, fmu=delivered.content)
                    report["runs"].append({"component": group, "job_id": job, "fmu": args.fmu,
                        "recovery_mode": recovery_mode, "source_job_id": source_job,
                        "reused_from": source_job if recovery_mode == "stage_cache" else None})
                parent_model = model.content
                data = ArtifactRef.from_value(next(iter(body["data_bindings"].values()))).local_path()
                with np.load(data, allow_pickle=False) as archive:
                    arrays = {key: archive[key] for key in archive.files}
                arrays["train_targets"] = arrays["train_targets"] + .1
                np.savez(root / "candidate.npz", **arrays)
                artifact = ArtifactRef.from_local_file("candidate-synthetic", root / "candidate.npz", kind="dataset", format="npz")
                parameters = body["recipe_snapshot"]["nodes"][0]["parameters"]
                evaluation = ArtifactRef.from_local_file("installed-assessment", data, kind="dataset", format="npz", metadata={
                    "contract_id": "grid-supervised-v1", "dataset_version": "installed-synthetic-v1",
                    "input_variables": parameters["input_variables"], "output_variables": parameters["output_variables"]}).to_dict()
                response = client.post("/jobs/" + job + "/candidates", json={"artifact": artifact.to_dict(), "reason": "installed package smoke", "epochs": 1,
                    "assessment": {"retention_data": evaluation, "adaptation_data": evaluation}})
                response.raise_for_status()
                child = response.json()["job_id"]
                status = wait(client, child)
                if child == job or status["summary"]["incremental"]["auto_publish"]:
                    raise ValueError("candidate isolation contract failed")
                assessment = status["summary"]["candidate_assessment"]
                if assessment["status"] != "review_required" or assessment["production_approved"]:
                    raise ValueError("assessment approval boundary failed")
                if client.get("/jobs/" + job + "/model").content != parent_model:
                    raise ValueError("parent was modified")
                client.get("/jobs/" + child + "/model").raise_for_status()
                report["runs"].append({"component": "cnn_candidate", "job_id": child, "parent_job_id": job})
                report["runs"].append(verify_hpo_retry(client, body, root))
                report["runs"].append(load_partial_verifier()(body, root / "partial"))
                if args.fmu:
                    from dsnnml.domain.cancellation import CancellationRequested, CancellationToken
                    from dsnnml.fmu.packaging import build_verified_fmu

                    source_model = root / "cancel_model.onnx"
                    source_model.write_bytes(parent_model)
                    destination = root / "previous.fmu"
                    destination.write_bytes(b"owned-previous-artifact")
                    checked = []
                    for point in ("fmu_before_build", "fmu_before_native_validation", "fmu_native_step", "fmu_before_publish"):
                        token = CancellationToken()

                        def check(current):
                            if current == point:
                                token.request("installed cancellation smoke")
                            token.raise_if_requested(current)

                        try:
                            build_verified_fmu(source_model, destination, check=check)
                        except CancellationRequested:
                            pass
                        else:
                            raise ValueError("FMU cancellation was not propagated: " + point)
                        if destination.read_bytes() != b"owned-previous-artifact" or list(root.glob("fmu-build-*")):
                            raise ValueError("FMU cancellation changed delivery or leaked temporary files")
                        checked.append(point)
                    report["fmu_cancellation_checks"] = checked
        report["status"] = "succeeded"
    except Exception as exc:
        report["error"] = {"type": type(exc).__name__, "message": str(exc)}
    args.report.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0 if report["status"] == "succeeded" else 1


if __name__ == "__main__":
    raise SystemExit(main())
