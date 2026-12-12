"""Explicit real-MinIO preparation recovery; not collected by ordinary pytest.

One synthetic CPU epoch (plus one source CNN epoch for CNN composition) in an
owned spawn process. Only its new SQLite database
gets fault triggers. No production mocks, historical proof edits or old objects.
"""

import hashlib
import json
import multiprocessing
import os
import sqlite3
import sys
from contextlib import closing, contextmanager
from copy import deepcopy
from pathlib import Path
from urllib.parse import unquote, urlsplit

import onnx  # noqa: F401 -- preserve qualified native import order
from fastapi.testclient import TestClient

from dsnnml.domain.artifacts import ArtifactRef
from dsnnml.service.app import create_app
from dsnnml.service.order_repository import ProductionOrderRepository
from dsnnml.service.runner import DefaultJobRunner, build_production_node_runner_registry
from dsnnml.service.s3_artifact_store import S3RemoteArtifactStore
from dsnnml.service.s3_publication_service import S3PublicationService
from dsnnml.service.stage_manifest import StageManifestStore
from scripts.verify_minio_publication import inventory, sdk
from tests.service.http_acceptance_support import wait_for_job as _wait
from tests.service.lstm_acceptance_support import snapshot_request as _request
from tests.service.minio_publication_acceptance import preserved, publication_api


def _prepare(output, config, common, writer, ready, release, graph_variant=None, cnn_variant=None, cnn_saved_lstm=False,
             graph_saved_gnn=False, graph_derived_pod=False):
    """The real preparer stays alive until the parent explicitly releases it."""
    try:
        jobs = output / "jobs"
        repository = ProductionOrderRepository(jobs)
        field = config.component != "LSTMBlackbox"
        temporal = config.execution_shape == "same_grid_temporal_v1"
        cnn = config.execution_shape == "cnn_temporal_v1"
        source_info = {}
        if cnn:
            from tests.service.cnn_publication_samples import (
                cnn_temporal_request,
                source_request,
                validate_variant,
            )
            from tests.service.s3_recovery_support import terminal

            validate_variant(config, cnn_variant, saved_lstm=cnn_saved_lstm)
            source_body, source_data = source_request(output, cnn_variant, idempotency_key="real-preparation-cnn-source")
            with TestClient(create_app(jobs_dir=jobs)) as api:
                submitted = api.post("/production-orders", json=source_body)
                assert submitted.status_code == 202, submitted.text
                source_id = submitted.json()["job_id"]
                source_state = terminal(api, source_id)
                assert source_state["status"] == "succeeded", source_state
                body = cnn_temporal_request(api, jobs / source_id, output, cnn_variant, saved_lstm=cnn_saved_lstm)
            data = Path(unquote(urlsplit(body["data_bindings"]["cnn.training_data"]["uri"]).path))
            source_info = dict(cnn_source_job_id=source_id, cnn_source_files=preserved(jobs / source_id),
                               cnn_source_record=repository.get_run_with_order(source_id),
                               cnn_source_input_relative=source_data.relative_to(output).as_posix())
        elif temporal:
            from tests.service.field_acceptance_support import temporal_request

            body, data = temporal_request(output)
        elif config.component == "FieldSurrogate":
            from tests.service.field_acceptance_support import field_request

            body, data = field_request(output)
        elif config.component == "GNNTopologyModel":
            from tests.service.field_acceptance_support import graph_request

            if graph_variant is None:
                body, data = graph_request(output)
            else:
                from tests.service.minio_field_publication_acceptance import variant_request

                body, data, _, _ = variant_request(output, graph_variant, saved_gnn=graph_saved_gnn, derived_pod=graph_derived_pod)
        else:
            body, data = _request(output), output / "windows.parquet"
            body["data_bindings"]["network.training_data"] = ArtifactRef.from_local_file(
                "lstm-windows", data, kind="dataset", format="parquet", version="synthetic-v1",
                metadata={"contract_id": "timeseries-supervised-v1"}).to_dict()
        body.update(initialization_policy="fresh", device="cpu", idempotency_key="real-preparation-root")
        if not field:
            body["recipe_snapshot"]["nodes"][0]["parameters"]["epochs"] = 1
        with closing(sqlite3.connect(repository.db_path)) as connection, connection:
            connection.execute("""CREATE TRIGGER fail_new_intent BEFORE UPDATE ON training_runs
                WHEN json_extract(NEW.status_json, '$.s3_publication') IS NOT NULL
                BEGIN SELECT RAISE(ABORT, 'synthetic intent commit failure'); END""")
            connection.execute("""CREATE TRIGGER fail_new_return BEFORE UPDATE ON training_runs
                WHEN json_extract(NEW.status_json, '$.s3_publication_preparation.state') = 'returned'
                BEGIN SELECT RAISE(ABORT, 'synthetic return receipt commit failure'); END""")
        # Preserve the original LSTM qualification path. Field qualification
        # must exercise the default isolated worker and its original receipt.
        runner = None if field else DefaultJobRunner(node_runners=build_production_node_runner_registry("LSTMBlackbox"))
        with closing(sdk(common, writer)) as client, S3RemoteArtifactStore(config.profile, client=client) as store:
            outputs = S3PublicationService(config, store)
            with TestClient(create_app(jobs_dir=jobs, runner=runner, s3_outputs=outputs)) as api:
                preflight = api.post("/production-orders/validate", json=body)
                assert preflight.status_code == 200 and preflight.json()["submission_ready"], preflight.text
                submitted = api.post("/production-orders", json=body)
                assert submitted.status_code == 202, submitted.text
                root = submitted.json()["job_id"]
                failed = _wait(api, root)
                assert failed["status"] == "failed" and failed["publication"]["status"] == "failed", failed
                original = repository.get_run_with_order(root)
                run = original["run"]
                assert "s3_publication" not in run and "s3_publication_execution" not in run
                assert run["s3_publication_handoff"]["phase"] == "preparing"
                assert run["s3_publication_preparation"]["state"] == "active"
                assert run["s3_publication_preparation_settlement"]["stop_confirmed"] is False
                files = preserved(jobs / root)
                intent = json.loads(run["s3_publication_preparation"]["intent_json"])
                model_relative = intent["objects"]["model"]["path"]
                assert {model_relative, "card.json"}.issubset(files)
                if not cnn:
                    assert any("checkpoint" in name for name in files)
                if field:
                    assert "inference_metadata.json" in files
                    if temporal or cnn:
                        resume_directory = "cnn_temporal_training" if cnn else "checkpoints/in_progress"
                        resumes = list((jobs / root / resume_directory).glob("*-resume.json"))
                        assert len(resumes) == 1
                        resume = json.loads(resumes[0].read_bytes())
                        checkpoint = resumes[0].parent / resume["checkpoint_file"]
                        assert checkpoint.parent == resumes[0].parent and checkpoint.name == resume["checkpoint_file"]
                        assert resume["completed_epoch"] == 1 and checkpoint.stat().st_size == resume["size_bytes"]
                        assert files[checkpoint.relative_to(jobs / root).as_posix()] == resume["sha256"]
                    else:
                        checkpoint = ("checkpoints/field_surrogate.pt" if config.component == "FieldSurrogate"
                                      else "checkpoints/network-gnn.pt")
                        assert checkpoint in files
                    stages = StageManifestStore(jobs / root / "stages").list()
                    assert stages and all(s["execution_runtime"]["executor"] == "node_process" for s in stages)
                    receipt = next(s["outputs"]["inference_metadata"] for s in stages if "inference_metadata" in s["outputs"])
                    assert intent["objects"]["inference_metadata"] == receipt
                    if temporal or cnn or config.component == "GNNTopologyModel":
                        decoder_id = "lstm" if cnn else ("decoder" if temporal else "reconstruct")
                        decoder = next(s for s in stages if s["node_id"] == decoder_id)
                        assert decoder["outputs"]["inference_metadata"] == receipt
                        metadata = json.loads((jobs / root / "inference_metadata.json").read_bytes())
                        expected_schema = (("cnn-temporal-inference-metadata-v3" if cnn_saved_lstm else
                                            "cnn-temporal-inference-metadata-v2" if cnn_variant else
                                            "cnn-temporal-inference-metadata-v1") if cnn else
                                           "temporal-field-inference-metadata-v1" if temporal else
                                           "graph-field-inference-metadata-v3" if graph_derived_pod else
                                           "graph-field-inference-metadata-v2" if graph_saved_gnn else "graph-field-inference-metadata-v1")
                        assert metadata["schema_version"] == expected_schema
                        if graph_saved_gnn or graph_derived_pod:
                            from tests.service.minio_field_publication_acceptance import (
                                verify_saved_graph_description,
                            )

                            verify_saved_graph_description(metadata, body, derived_pod=graph_derived_pod)
                        if cnn_variant or cnn_saved_lstm or graph_saved_gnn or graph_derived_pod:
                            assert intent["schema_version"] == "s3-publication-intent-" + config.contract_version
                            assert intent["variant_scope"] == config.variant_scope
                        if cnn_variant:
                            assert metadata["cnn_source_evidence"]["structure"]["component_definition"] == source_body[
                                "recipe_snapshot"]["nodes"][0]["parameters"]["component_definition"]
                        if cnn_saved_lstm:
                            assert metadata["lstm_definition"] == body["recipe_snapshot"]["nodes"][1]["parameters"]["component_definition"]
                            assert metadata["lstm_structure"] == {"hidden_dims": [4, 3], "dropout": .2}
                denied = api.post(f"/jobs/{root}/retry", json={"idempotency_key": "owner-still-alive"})
                assert denied.status_code == 409, denied.text
                assert len(api.get("/jobs").json()["jobs"]) == (2 if cnn else 1)
                assert repository.get_run_with_order(root) == original
                assert preserved(jobs / root) == files
        # Remove only this test's injected failure, never change source records.
        with closing(sqlite3.connect(repository.db_path)) as connection, connection:
            connection.execute("DROP TRIGGER fail_new_intent")
            connection.execute("DROP TRIGGER fail_new_return")
        held_data = data.with_suffix(".unavailable")
        assert not held_data.exists()
        data.rename(held_data)
        if cnn:
            assert not source_data.with_suffix(".unavailable").exists()
            source_data.rename(source_data.with_suffix(".unavailable"))
        result = dict(status="ready", root_job_id=root, failed_run=failed,
                      original_record=original, original_files=files,
                      model_relative=model_relative, input_relative=data.relative_to(output).as_posix(), **source_info)
    except BaseException as error:
        result = dict(status="failed", error_type=type(error).__name__)
        with (output / "preparer-result.json").open("x", encoding="utf-8") as stream:
            json.dump(result, stream, ensure_ascii=False, indent=2)
        ready.set()
        raise
    with (output / "preparer-result.json").open("x", encoding="utf-8") as stream:
        json.dump(result, stream, ensure_ascii=False, indent=2)
    ready.set()
    if not release.wait(timeout=30):
        os._exit(79)
    os._exit(78)


@contextmanager
def _unavailable_cnn_source(output, result):
    """Temporarily withhold only this acceptance's synthetic source; always restore."""
    source_id = result.get("cnn_source_job_id")
    if source_id is None:
        yield
        return
    jobs = output / "jobs"
    source = jobs / source_id
    assert source.parent.resolve() == jobs.resolve() and source.name == source_id
    held = source.with_name(source.name + "-unavailable")
    assert source.is_dir() and not held.exists()
    assert preserved(source) == result["cnn_source_files"]
    source.rename(held)
    try:
        yield
        assert not source.exists()
    finally:
        held.rename(source)
    assert preserved(source) == result["cnn_source_files"]
    assert ProductionOrderRepository(jobs).get_run_with_order(source_id) == result["cnn_source_record"]


def verify_http(*, output, config, config_path, common, writer, replacement, tag, owner, graph_variant=None,
                cnn_variant=None, cnn_saved_lstm=False, graph_saved_gnn=False, graph_derived_pod=False):
    if sys.platform != "linux":
        raise ValueError("Linux only; WIN01 normal Windows HTTP remains pending")
    if (graph_saved_gnn is not False or graph_derived_pod is not False
            or config.variant_scope in {"graph_saved_gnn", "graph_derived_pod"}):
        from tests.service.minio_field_publication_acceptance import validate_graph_variant

        validate_graph_variant(config, graph_variant, saved_gnn=graph_saved_gnn, derived_pod=graph_derived_pod)
    if (config.execution_shape not in {None, "same_grid_temporal_v1", "cnn_temporal_v1"}
            or config.execution_shape is None and config.component not in {"LSTMBlackbox", "FieldSurrogate", "GNNTopologyModel"}):
        raise ValueError("preparation qualification supports LSTM, fixed/explicit field or preset temporal shapes only")
    if graph_variant is not None and (config.component != "GNNTopologyModel" or config.execution_shape is not None
            or not (graph_variant in {"gat-no-pinn", "gat-fixed-pinn", "sage-no-pinn", "sage-two-vars"}
                    or graph_derived_pod and graph_variant == "sage-automatic")):
        raise ValueError("unsupported explicit graph preparation variant")
    if config.execution_shape == "cnn_temporal_v1" or cnn_variant is not None or cnn_saved_lstm is not False:
        from tests.service.cnn_publication_samples import validate_variant

        validate_variant(config, cnn_variant, saved_lstm=cnn_saved_lstm)
    context = multiprocessing.get_context("spawn")
    ready, release = context.Event(), context.Event()
    process = context.Process(target=_prepare, args=(output, config, common, writer, ready, release, graph_variant, cnn_variant, cnn_saved_lstm, graph_saved_gnn, graph_derived_pod))
    process.start()
    try:
        assert ready.wait(timeout=90), "owned minimal CPU preparation did not finish"
        result = json.loads((output / "preparer-result.json").read_text("utf-8"))
        assert result["status"] == "ready", result
        assert not [row for row in inventory(owner) if row[0].startswith(config.profile.write_prefixes[0])]
        release.set()
        process.join(timeout=10)
        assert process.exitcode == 78, "preparer real exit was not observed"
    finally:
        release.set()
        if process.is_alive():
            process.terminate()
            process.join(timeout=5)
        if process.is_alive():
            process.kill()
            process.join(timeout=5)
        process.close()
    jobs, root = output / "jobs", result["root_job_id"]
    repository = ProductionOrderRepository(jobs)
    original, files = result["original_record"], result["original_files"]
    root_count = 2 if config.execution_shape == "cnn_temporal_v1" else 1
    checks = ["real_intent_and_return_receipt_commit_failure_retains_preparing_gate_no_remote_object",
              "live_preparer_http_retry409_no_new_run_no_fabricated_stop",
              "owned_preparer_exited78_before_recovery"]
    with _unavailable_cnn_source(output, result), publication_api(output, config_path, config.sha256, replacement) as api:
        model = jobs / root / result["model_relative"]
        required = [model]
        if config.component != "LSTMBlackbox":
            required.append(jobs / root / "inference_metadata.json")
        for asset in required:
            held = asset.with_name(asset.name + ".test-held")
            assert not held.exists()
            asset.rename(held)
            try:
                denied = api.post(f"/jobs/{root}/retry", json={"idempotency_key": "missing-" + asset.name})
                assert denied.status_code == 409, denied.text
                assert len(api.get("/jobs").json()["jobs"]) == root_count
                assert not [row for row in inventory(owner) if row[0].startswith(config.profile.write_prefixes[0])]
            finally:
                held.rename(asset)
        observed = repository.get_run_with_order(root)
        assert observed["run"]["s3_publication_preparation"]["outcome"] == "process_exit"
        assert observed["run"]["s3_publication_preparation_settlement"] == original["run"]["s3_publication_preparation_settlement"]
        left, right = deepcopy(original), deepcopy(observed)
        left["run"].pop("s3_publication_preparation")
        right["run"].pop("s3_publication_preparation")
        assert left == right and preserved(jobs / root) == files
        checks.append("missing_original_model_http409_before_remote_writes_actual_stop_only_change_negative_closure_retained")
        retry = api.post(f"/jobs/{root}/retry", json={"idempotency_key": "prepare-only-publication"})
        assert retry.status_code == 202, retry.text
        child = retry.json()["job_id"]
        succeeded = _wait(api, child)
        assert succeeded["status"] == "succeeded", succeeded
        assert succeeded["publication"]["publication_only"] is True
        assert succeeded["publication"]["source_run_id"] == root
        expected_roles = {"model", "model_card", "manifest"}
        if config.component != "LSTMBlackbox":
            expected_roles.add("inference_metadata")
        assert set(succeeded["publication"]["objects"]) == expected_roles
        assert succeeded["summary"] == result["failed_run"]["summary"]
        assert succeeded["acceptance"] == result["failed_run"]["acceptance"]
        repeated = api.post(f"/jobs/{root}/retry", json={"idempotency_key": "prepare-only-publication"})
        assert repeated.status_code == 202 and repeated.json()["job_id"] == child
        assert repeated.json()["idempotent_replay"] is True
        assert len(api.get("/jobs").json()["jobs"]) == root_count + 1
        assert api.get(f"/jobs/{root}").json() == result["failed_run"]
        assert repository.get_run_with_order(root) == observed
        assert preserved(jobs / root) == files and not (jobs / child / "onnx").exists()
        assert not (output / result["input_relative"]).exists()
        if config.execution_shape == "cnn_temporal_v1":
            assert not (jobs / result["cnn_source_job_id"]).exists()
            assert not (output / result["cnn_source_input_relative"]).exists()
        assert not StageManifestStore(jobs / child / "stages").list()
        assert not (jobs / child / "inference_metadata.json").exists()
        assert not [e for e in api.get(f"/jobs/{child}/events").json() if e["event"] == "epoch"]
        child_record = repository.get_run(child)
        assert child_record["attempt"] == 2
        assert [a["run_id"] for a in child_record["s3_publication_retry"]["ancestors"]] == [root]
        assert child_record["s3_publication"]["intent_json"] == original["run"]["s3_publication_preparation"]["intent_json"]
        with S3RemoteArtifactStore.connect(config.profile, **replacement) as store:
            for role, receipt in succeeded["publication"]["objects"].items():
                with store.open_reader(receipt["uri"]) as stream:
                    payload = stream.read()
                assert len(payload) == receipt["size_bytes"]
                assert "sha256:" + hashlib.sha256(payload).hexdigest() == receipt["checksum"]
                if role != "manifest":
                    relative = json.loads(original["run"]["s3_publication_preparation"]["intent_json"])["objects"][role]["path"]
                    local = jobs / root / relative
                    assert payload == local.read_bytes()
                    if role == "model" and graph_variant is not None:
                        from tests.service.minio_field_publication_acceptance import (
                            verify_graph_export,
                        )

                        verify_graph_export(payload, jobs / root,
                            aggregator="sage" if graph_variant.startswith("sage-") else "gat",
                            n_vars=2 if graph_variant == "sage-two-vars" else 1, saved_gnn=(graph_saved_gnn or graph_derived_pod), derived_pod=graph_derived_pod)
                    if role == "inference_metadata":
                        description = json.loads(payload)
                        assert description["source_run_id"] == root
                        if config.execution_shape is not None:
                            assert description["execution_shape"] == config.execution_shape and "component" not in description
                            assert description["inference"]["state"] == "none"
                            port = "cnn.training_data" if config.execution_shape == "cnn_temporal_v1" else "pod.snapshots"
                            if config.execution_shape == "cnn_temporal_v1":
                                assert description["cnn_source"]["source_job_id"] == result["cnn_source_job_id"]
                            binding = original["order"]["data_bindings"][port]
                            assert description["source_data"][port] == {
                                k: binding[k] for k in ("artifact_id", "version", "checksum")}
                        else:
                            assert description["component"] == config.component
                            if graph_variant == "sage-two-vars":
                                assert description["variables"]["outputs"] == ["pressure", "temperature"]
                                assert description["variables"]["output_units"] == ["Pa", "K"]
                                assert description["topology"]["layout"] == "node_major_variable_minor"
                                assert description["inference"]["outputs"] == [{"name": "field", "dtype": "float32", "shape": ["batch", 16]}]
                else:
                    manifest = json.loads(payload)
                    assert manifest["schema_version"] == "s3-run-manifest-" + config.contract_version
                    if cnn_variant or cnn_saved_lstm or graph_saved_gnn or graph_derived_pod:
                        assert manifest["variant_scope"] == config.variant_scope
                    if config.contract_version == "v1":
                        assert "component" not in manifest
                    elif config.execution_shape is not None:
                        assert manifest["execution_shape"] == config.execution_shape and "component" not in manifest
                    else:
                        assert manifest["component"] == config.component
        rows = [row for row in inventory(owner) if row[0].startswith(config.profile.write_prefixes[0])]
        assert len(rows) == len(expected_roles) and all(row[2] == "Versions" for row in rows)
        checks.extend(["real_loopback_http_new_run_only_publication_input_unavailable",
                       "original_intent_budget_ancestor_results_model_card_checkpoint_bytes_preserved",
                       "all_real_fixed_version_receipts_full_read_digest_size_original_bytes_idempotence"])
        if config.component != "LSTMBlackbox":
            checks.extend(["default_isolated_field_original_metadata_receipt_matches_preparation_intent",
                           "missing_original_metadata_http409_no_reconstruction_or_remote_writes"])
        if config.execution_shape == "same_grid_temporal_v1":
            checks.append("original_temporal_progress_decoder_receipt_and_v3_identity_preserved_not_a_component")
        if config.execution_shape == "cnn_temporal_v1":
            checks.append("original_CNN_progress_lstm_receipt_" + config.contract_version +
                          "_identity_preserved_source_and_both_inputs_unavailable")
        if graph_variant is not None:
            checks.append("actual_" + ("derived_pod_saved" if graph_derived_pod else "saved" if graph_saved_gnn else "preset") + "_graph_checkpoint_and_remote_ONNX_batch1_2_4_numerical_match")
    source_evidence = ({k: result[k] for k in ("cnn_source_job_id", "cnn_source_files")}
                       if config.execution_shape == "cnn_temporal_v1" else {})
    if source_evidence:
        source_evidence["cnn_source_training_epochs"] = 1
    return dict(checks=checks, root_job_id=root, retry_job_id=child,
        training_executed=True, training_epochs=1, retry_training_executed=False,
        algorithm_http_verified=True, http_transport="owned_preparer_TestClient_retry_real_loopback_CLI",
        failed_run=result["failed_run"], succeeded_run=succeeded, original_files=files,
        preparer_exit_code=78, original_negative_closure_preserved=True,
        lost_reply_mode="not exercised; real SQLite intent/return commit abort in new synthetic database",
        stop_scope="original synchronous preparer only, not all training descendants", **source_evidence,
        **({"graph_variant": graph_variant, "verified_graph": dict(
            aggregator="sage" if graph_variant.startswith("sage-") else "gat", n_heads=1 if (graph_saved_gnn or graph_derived_pod) and graph_variant.startswith("sage-") else 2,
            n_vars=2 if graph_variant == "sage-two-vars" else 1, fixed_pinn=graph_variant == "gat-fixed-pinn",
            onnx_batches=[1, 2, 4])} if graph_variant is not None else {}))
