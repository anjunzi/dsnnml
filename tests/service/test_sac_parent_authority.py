"""One tiny real CPU parent; read-only authority/file tamper checks."""

import copy
import hashlib
import json
import subprocess

import numpy as np
import onnx  # noqa: F401 -- Windows native import order
import pytest
import torch
from fastapi.testclient import TestClient

from dsnnml.service.app import create_app
from dsnnml.service.candidate_parent import CandidateParentError
from dsnnml.service.node_runner import FunctionNodeRunner, NodeRunnerRegistry
from dsnnml.service.runner import DefaultJobRunner
from dsnnml.service.sac_execution import execute_sac
from dsnnml.service.sac_parent_authority import inspect_sac_parent_files
from dsnnml.service.sac_parent_numerical import inspect_sac_parent_numerical
from dsnnml.service.sac_parent_preview import sac_parent_preview
from tests.domain.test_sac_semantics import declaration
from tests.service.test_sac_designed_training import custom_request
from tests.service.test_sac_simulation import environment, wait


@pytest.mark.parametrize("initialization", ["runtime_policy", "fresh"])
def test_owned_files_and_fail_closed_mutations(tmp_path, initialization, monkeypatch):
    registry = NodeRunnerRegistry()
    registry.register(FunctionNodeRunner("SACAgent", execute_sac))
    app = create_app(jobs_dir=tmp_path / "jobs", runner=DefaultJobRunner(node_runners=registry))
    with TestClient(app) as client:
        body = custom_request(environment(tmp_path / "environment.npz"))
        body["initialization_policy"] = initialization
        raw = declaration()
        raw["state_variables"] = raw["state_variables"][:1]
        next(iter(body["data_bindings"].values()))["metadata"]["control_semantics"] = raw
        response = client.post("/production-orders", json=body)
        assert response.status_code == 202, response.text
        job_id = response.json()["job_id"]
        assert wait(client, job_id)["status"] == "succeeded"
        manager = app.state.manager
        root = manager._job_dir(job_id)
        before = {str(p): p.read_bytes() for p in root.rglob("*") if p.is_file()}
        result = inspect_sac_parent_files(manager._orders, manager.jobs_dir, job_id)
        assert result["file_status"] == "verified"
        assert result["eligibility"] == "not_fully_evaluated"
        assert result["submission_status"] == "not_available"
        assert set(result["artifact_sha256"]) == {"model", "checkpoint", "selected_weights", "base_card"}
        order = manager.require_order_snapshot(job_id)
        rng = torch.get_rng_state().clone()
        numerical = inspect_sac_parent_numerical(root, order, result)
        assert numerical["numerical_status"] == "verified"
        assert numerical["submission_status"] == "not_available"
        assert torch.equal(rng, torch.get_rng_state())
        preview = sac_parent_preview(manager._orders, manager.jobs_dir, job_id)
        assert preview["numerical_status"] == "verified"
        assert preview["eligibility"] == "not_fully_evaluated"
        response = client.get(f"/jobs/{job_id}/candidate-parent-validation")
        assert response.status_code == 200, response.text
        public = response.json()
        assert public["check_scope"] == "sac_parent_numerical"
        assert public["eligible"] and not public["issues"]
        assert public["submission_status"] == "not_available"
        assert "sac_candidate_runtime_compatibility" in public["pending_checks"]
        assert public["observed_hashes"]["selected_content"] == preview["selected_content_sha256"]
        from dsnnml.domain.artifacts import ArtifactRef

        with np.load(tmp_path / "environment.npz", allow_pickle=False) as archive:
            arrays = {key: archive[key].copy() for key in archive.files}
        for key in arrays:
            if key.endswith("initial_states"):
                arrays[key] *= .7
        candidate_path = tmp_path / "candidate.npz"
        np.savez(candidate_path, **arrays)
        candidate_artifact = ArtifactRef.from_local_file("candidate", candidate_path, kind="dataset", format="npz",
            metadata={"contract_id": "offline-control-v1", "control_semantics": raw}).to_dict()
        candidate_request = dict(schema_version="1.0", environment=candidate_artifact,
            parameters=dict(episodes=2, horizon=4, batch_size=2, lr=.0001, seed=19))
        endpoint = f"/jobs/{job_id}/sac-candidates/validate"
        candidate_response = client.post(endpoint, json=candidate_request)
        assert candidate_response.status_code == 200, candidate_response.text
        candidate_report = candidate_response.json()
        assert candidate_report["eligible"] and candidate_report["submission_status"] == "not_available"
        assert "direct_parent_split_separation" in candidate_report["checked"]
        assert "sac_candidate_runtime_compatibility" in candidate_report["pending_checks"]
        assert candidate_report["observed_hashes"]["candidate_environment"] == candidate_artifact["checksum"][7:]
        if initialization == "runtime_policy":
            # Observe the future default node-spawn route, without dispatching a
            # training job or changing the parent's historical inline execution.
            with monkeypatch.context() as patch:
                patch.setattr(manager, "_runner", DefaultJobRunner())
                runtime_report = client.post(endpoint, json=candidate_request).json()
            assert runtime_report["eligible"], runtime_report
            assert "sac_spawn_startup_runtime" in runtime_report["checked"]
            assert "sac_execution_runtime_recheck" in runtime_report["pending_checks"]
            assert runtime_report["submission_status"] == "conditional"
            from dsnnml.service.sac_candidate_execution import fit_sac_candidate_order
            from dsnnml.service.sac_candidate_order import prepare_sac_candidate_order

            prepared = prepare_sac_candidate_order(manager._orders.get_run_with_order(job_id), candidate_request,
                {**runtime_report, "submission_status": "not_available"}, preview["parent_runtime"], idempotency_key="internal-execution")
            states = []
            policy, trained = fit_sac_candidate_order(manager._orders, manager.jobs_dir, prepared["order"],
                on_episode=states.append)
            assert trained["updates"] == 7 and trained["resumed_from_episode"] == 0
            assert trained["candidate_initialization"]["parent_training_id"] == order["order_id"]
            resumed, recovered = fit_sac_candidate_order(manager._orders, manager.jobs_dir, prepared["order"],
                resume=states[-1])
            assert recovered["resumed_from_episode"] == 2 and recovered["updates"] == 7
            assert all(torch.equal(value, resumed.state_dict()[key]) for key, value in policy.state_dict().items())
            from dsnnml.service.sac_candidate_order import CONTRACT
            from dsnnml.service.sac_candidate_training import train_sac_candidate_run
            from dsnnml.training.resume_checkpoint import RunCheckpointStore

            # Test-only lifecycle registration; the public submit route stays
            # closed. Exercise real SQLite, files, fit and durable retry.
            candidate_order = prepared["order"]
            initial = dict(job_id="internal-candidate", order_id=candidate_order["order_id"], status="pending",
                submitted_at=manager._orders.get_run_with_order(job_id)["run"]["submitted_at"],
                device="cpu", internal_execution_contract=CONTRACT, delivery_options=candidate_order["delivery_options"],
                source_job_id="", root_job_id="internal-candidate", attempt=1)
            manager._orders.reserve(order=candidate_order, job_id=initial["job_id"],
                request_fingerprint=prepared["reservation_fingerprint"], idempotency_key=prepared["reservation_key"],
                initial_run=initial, authority_observations=(manager._orders.get_run_with_order(job_id),))

            def save_run(record):
                manager._orders.upsert_run(record)
                directory = manager.jobs_dir / record["job_id"]
                directory.mkdir(exist_ok=True)
                (directory / "order.json").write_text(json.dumps(candidate_order), encoding="utf-8")
                (directory / "status.json").write_text(json.dumps(record), encoding="utf-8")
                return directory

            active = {**initial, "status": "running"}
            child_root = save_run(active)
            original_save = RunCheckpointStore.save

            def fail_after_save(store, payload, **kwargs):
                original_save(store, payload, **kwargs)
                raise RuntimeError("injected durable episode failure")

            with monkeypatch.context() as patch:
                patch.setattr(RunCheckpointStore, "save", fail_after_save)
                with pytest.raises(RuntimeError, match="durable episode"):
                    train_sac_candidate_run(manager._orders, manager.jobs_dir, active["job_id"])
            save_run({**active, "status": "failed"})
            source_files = {p.name: p.read_bytes() for p in (child_root / "checkpoints/in_progress").iterdir()}
            retry_run = {**active, "job_id": "internal-retry", "source_job_id": active["job_id"], "attempt": 2}
            save_run(retry_run)
            retry_policy, retry_report = train_sac_candidate_run(manager._orders, manager.jobs_dir, retry_run["job_id"])
            assert retry_report["resumed_from_episode"] == 1 and retry_report["updates"] == 7
            assert retry_report["resume_source_job_id"] == active["job_id"]
            assert all(torch.equal(value, retry_policy.state_dict()[key]) for key, value in policy.state_dict().items())
            assert source_files == {p.name: p.read_bytes() for p in (child_root / "checkpoints/in_progress").iterdir()}
            save_run({**retry_run, "source_job_id": job_id})
            with pytest.raises(ValueError, match="not the model parent"):
                train_sac_candidate_run(manager._orders, manager.jobs_dir, retry_run["job_id"])
            retry_root = save_run(retry_run)
            local_manifest = next((retry_root / "checkpoints/in_progress").glob("*-resume.json"))
            saved_manifest = local_manifest.read_bytes()
            local_manifest.write_text("{}", encoding="utf-8")
            with pytest.raises(ValueError):
                train_sac_candidate_run(manager._orders, manager.jobs_dir, retry_run["job_id"])
            local_manifest.write_bytes(saved_manifest)
            from dsnnml.service.node_runner import (
                NodeExecutionContext,
                NodeExecutionEnvelope,
                NodeRuntimeResources,
            )
            from dsnnml.service.sac_candidate_dispatch import dispatch_sac_candidate_node
            from dsnnml.service.sac_candidate_node import execute_sac_candidate
            from dsnnml.service.sac_candidate_order import _digest

            inputs = {"environment": ArtifactRef.from_value(candidate_artifact)}
            fingerprint = _digest({"contract": CONTRACT, "order": candidate_order})
            envelope = NodeExecutionEnvelope(graph_id=candidate_order["recipe_snapshot"]["graph_id"],
                component="SACAgent", node_id="agent", stage_id="stage-1", inputs=inputs,
                input_ports=("environment",), output_ports=("policy",),
                parameters=candidate_order["recipe_snapshot"]["nodes"][0]["parameters"], execution_fingerprint=fingerprint)
            node_context = NodeExecutionContext(component="SACAgent", node_id="agent", stage_id="stage-1", inputs=inputs,
                execution_fingerprint=fingerprint, envelope=envelope,
                runtime=NodeRuntimeResources.from_local_workspace(retry_run["job_id"], retry_root))
            delivered = dispatch_sac_candidate_node(manager._orders, manager.jobs_dir, retry_run["job_id"])
            assert delivered.outputs["summary"]["resumed_from_episode"] == 2
            assert delivered.outputs["summary"]["updates"] == 7
            delivered_card = json.loads((retry_root / "sac/card.json").read_text(encoding="utf-8"))
            assert delivered_card["job_id"] == retry_run["job_id"]
            assert delivered_card["training"]["candidate_initialization"]["parent_training_id"] == order["order_id"]
            assert (retry_root / "onnx/blackbox_step.onnx").is_file()
            assert (retry_root / "sac/selected_weights.pt").is_file()
            candidate_stage = json.loads(next((retry_root / "stages").glob("*.json")).read_text(encoding="utf-8"))
            assert candidate_stage["status"] == "succeeded" and not candidate_stage["cache_reusable"]
            assert candidate_stage["execution_runtime"]["executor"] == "node_process"
            assert candidate_stage["execution_fingerprint"] == fingerprint
            assert {"model", "checkpoint", "selected_weights", "base_card"} <= set(candidate_stage["artifact_integrity"])
            # A completed candidate has its own candidate-stage fingerprint,
            # not the ordinary SAC stage fingerprint. Inspect without training.
            save_run({**retry_run, "status": "succeeded"})
            candidate_observation = inspect_sac_parent_files(manager._orders, manager.jobs_dir, retry_run["job_id"])
            assert candidate_observation["execution_fingerprint"] == fingerprint
            candidate_numeric = inspect_sac_parent_numerical(retry_root, candidate_order, candidate_observation)
            assert candidate_numeric["numerical_status"] == "verified"
            from dsnnml.service.sac_parent_numerical import load_sac_parent_source

            candidate_source = load_sac_parent_source(retry_root, candidate_order, candidate_observation)
            assert candidate_source["context"]["candidate"]["parent_training_id"] == order["order_id"]
            assert candidate_source["context"]["training_id"] == candidate_order["order_id"]
            # Service authority does not accept even coherent card/stage hashes
            # when direct lineage is different from the immutable admission.
            candidate_card_path = retry_root / "sac/card.json"
            candidate_stage_path = next((retry_root / "stages").glob("*.json"))
            saved_card, saved_stage = candidate_card_path.read_bytes(), candidate_stage_path.read_bytes()
            changed_card = json.loads(saved_card)
            changed_card["training"]["candidate_initialization"]["parent_weights_sha256"] = "0" * 64
            candidate_card_path.write_text(json.dumps(changed_card), encoding="utf-8")
            changed_stage = json.loads(saved_stage)
            changed_stage["outputs"]["summary"]["candidate_initialization"] = changed_card["training"]["candidate_initialization"]
            changed_stage["artifact_integrity"]["base_card"].update(
                sha256=hashlib.sha256(candidate_card_path.read_bytes()).hexdigest(),
                size_bytes=candidate_card_path.stat().st_size)
            candidate_stage_path.write_text(json.dumps(changed_stage), encoding="utf-8")
            with pytest.raises(CandidateParentError):
                inspect_sac_parent_files(manager._orders, manager.jobs_dir, retry_run["job_id"])
            candidate_card_path.write_bytes(saved_card)
            candidate_stage_path.write_bytes(saved_stage)
            save_run(retry_run)
            bad_context = copy.copy(node_context)
            bad_context.execution_fingerprint = "0" * 64
            with pytest.raises(ValueError, match="authoritative order"):
                execute_sac_candidate(bad_context)
            changed_order = copy.deepcopy(prepared["order"])
            changed_order["recipe_snapshot"]["nodes"][0]["parameters"]["gamma"] = .9
            with pytest.raises(ValueError):
                fit_sac_candidate_order(manager._orders, manager.jobs_dir, changed_order)
        duplicate = copy.deepcopy(candidate_request)
        duplicate["environment"] = next(iter(body["data_bindings"].values()))
        rejected_data = client.post(endpoint, json=duplicate).json()
        assert not rejected_data["eligible"] and rejected_data["submission_status"] == "not_available"
        invalid_request = copy.deepcopy(candidate_request)
        invalid_request["parameters"]["gamma"] = .95
        assert client.post(endpoint, json=invalid_request).status_code == 422
        assert client.post("/jobs/missing/sac-candidates/validate", json=candidate_request).status_code == 404
        from dsnnml.service import sac_parent_preview as preview_module

        def timeout(*args, **kwargs):
            raise subprocess.TimeoutExpired("sac-preview", 45)

        with monkeypatch.context() as patch:
            patch.setattr(preview_module.subprocess, "run", timeout)
            with pytest.raises(CandidateParentError, match="SAC_PARENT_NUMERICAL_INVALID"):
                sac_parent_preview(manager._orders, manager.jobs_dir, job_id)
            rejected = client.get(f"/jobs/{job_id}/candidate-parent-validation").json()
            assert not rejected["eligible"] and rejected["submission_status"] == "not_available"
            assert rejected["issues"][0]["code"] == "SAC_PARENT_NUMERICAL_INVALID"
            assert str(tmp_path) not in json.dumps(rejected)
        assert preview_module._SLOT.acquire(blocking=False)
        try:
            with pytest.raises(CandidateParentError, match="SAC_PARENT_PREVIEW_BUSY"):
                sac_parent_preview(manager._orders, manager.jobs_dir, job_id)
        finally:
            preview_module._SLOT.release()
        assert before == {str(p): p.read_bytes() for p in root.rglob("*") if p.is_file()}
        # Only files inside the test's temporary Run are mutated and restored.
        stage_path = next((root / "stages").glob("*.json"))
        stage = json.loads(stage_path.read_text(encoding="utf-8"))
        # Coherent file hashes are insufficient: wrong Actor and wrong selection
        # still must fail numerical validation (without another training run).
        policy_path = root / "sac/policy.pt"
        for fault in ("actor", "best_episode", "dimensions"):
            policy = torch.load(policy_path, weights_only=True)
            if fault == "actor":
                next(iter(policy["state_dict"].values())).add_(1)
            elif fault == "best_episode":
                policy["report"]["best_episode"] = 99
            else:
                policy["state_dim"] = 2
            torch.save(policy, policy_path)
            changed = copy.deepcopy(stage)
            changed["artifact_integrity"]["checkpoint"].update(
                sha256=hashlib.sha256(policy_path.read_bytes()).hexdigest(), size_bytes=policy_path.stat().st_size)
            stage_path.write_text(json.dumps(changed), encoding="utf-8")
            observed = inspect_sac_parent_files(manager._orders, manager.jobs_dir, job_id)
            with pytest.raises(ValueError):
                inspect_sac_parent_numerical(root, order, observed)
            policy_path.write_bytes(before[str(policy_path)])
            stage_path.write_bytes(before[str(stage_path)])
        env_path = tmp_path / "environment.npz"
        env_bytes = env_path.read_bytes()
        env_path.write_bytes(b"invalid environment")
        with pytest.raises(ValueError, match="checksum"):
            inspect_sac_parent_numerical(root, order, result)
        env_path.write_bytes(env_bytes)
        for field, value in (("execution_fingerprint", "0" * 64), ("node_id", "other"), ("status", "failed")):
            invalid = copy.deepcopy(stage)
            invalid[field] = value
            stage_path.write_text(json.dumps(invalid), encoding="utf-8")
            with pytest.raises(CandidateParentError):
                inspect_sac_parent_files(manager._orders, manager.jobs_dir, job_id)
            stage_path.write_bytes(before[str(stage_path)])
        for relative in ("sac/selected_weights.pt", "sac/policy.pt", "onnx/blackbox_step.onnx", "sac/card.json"):
            path = root / relative
            path.write_bytes(b"corrupt")
            with pytest.raises(CandidateParentError):
                inspect_sac_parent_files(manager._orders, manager.jobs_dir, job_id)
            path.write_bytes(before[str(path)])
        original = manager._orders.get_run_with_order(job_id)

        # Even a coherently rehashed card cannot change order-bound semantics.
        card_path = root / "sac/card.json"
        card = json.loads(card_path.read_text(encoding="utf-8"))
        card["training"]["control_semantics"]["definition"]["time_step_seconds"] = 2.0
        card_path.write_text(json.dumps(card), encoding="utf-8")
        changed = copy.deepcopy(stage)
        changed["artifact_integrity"]["base_card"].update(
            sha256=hashlib.sha256(card_path.read_bytes()).hexdigest(), size_bytes=card_path.stat().st_size)
        stage_path.write_text(json.dumps(changed), encoding="utf-8")
        with pytest.raises(CandidateParentError):
            inspect_sac_parent_files(manager._orders, manager.jobs_dir, job_id)
        card_path.write_bytes(before[str(card_path)])
        stage_path.write_bytes(before[str(stage_path)])

        class Repository:
            def __init__(self, record, changing=False):
                self.record, self.changing, self.calls = record, changing, 0

            def get_run_with_order(self, requested):
                assert requested == job_id
                self.calls += 1
                value = copy.deepcopy(self.record)
                if self.changing and self.calls > 1:
                    value["run"]["status"] = "failed"
                return value

        for field, value in (("status", "failed"), ("device", "cuda"), ("order_id", "other")):
            invalid = copy.deepcopy(original)
            invalid["run"][field] = value
            with pytest.raises(CandidateParentError):
                inspect_sac_parent_files(Repository(invalid), manager.jobs_dir, job_id)
        with pytest.raises(CandidateParentError):
            inspect_sac_parent_files(Repository(original, changing=True), manager.jobs_dir, job_id)
        missing = copy.deepcopy(original)
        next(iter(missing["order"]["data_bindings"].values()))["metadata"].pop("control_semantics")
        order_path = root / "order.json"
        order_path.write_text(json.dumps(missing["order"]), encoding="utf-8")
        with pytest.raises(CandidateParentError):
            inspect_sac_parent_files(Repository(missing), manager.jobs_dir, job_id)
        order_path.write_bytes(before[str(order_path)])
        for invalid_id in ("../escape", "", None):
            with pytest.raises(CandidateParentError):
                inspect_sac_parent_files(manager._orders, manager.jobs_dir, invalid_id)
        assert len(client.get("/jobs").json()["jobs"]) == (3 if initialization == "runtime_policy" else 1)
