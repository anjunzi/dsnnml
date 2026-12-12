"""Owned running HTTP publisher exit against real MinIO; explicit command only.

The SDK pause is after a real metadata commit, before returning its receipt.
Only the spawn-owned service is killed. This is not a network partition, a
training-in-progress crash, or proof about arbitrary training descendants.
"""
import hashlib
import json
import multiprocessing
import socket
import sys
import time
from contextlib import closing
from pathlib import Path
from urllib.parse import unquote, urlsplit

import httpx
import onnx  # noqa: F401 -- qualified native initialization order
import uvicorn

from dsnnml.service.app import create_app
from dsnnml.service.order_repository import ReadOnlyRunRepository
from dsnnml.service.s3_artifact_store import S3RemoteArtifactStore
from dsnnml.service.s3_publication_service import S3PublicationService
from dsnnml.service.stage_manifest import StageManifestStore
from scripts.verify_minio_publication import inventory, sdk
from tests.service.cnn_publication_samples import (
    cnn_temporal_request,
    source_request,
    validate_variant,
)
from tests.service.field_acceptance_support import field_request
from tests.service.http_acceptance_support import wait_for_job as _wait
from tests.service.minio_preparation_acceptance import _unavailable_cnn_source
from tests.service.minio_publication_acceptance import preserved, publication_api


def _serve(output, config, common, writer, port, reached, fault="metadata"):
    """Unmodified app/runner; injection only at the external SDK result boundary."""
    object_name = {"metadata": "inference_metadata.json", "manifest": "manifest.json"}[fault]
    with closing(sdk(common, writer)) as client:
        def hold_metadata_reply(model, parsed, context, **_):
            key = context.get("s3_redirect", {}).get("params", {}).get("Key", "")
            if model.name == "PutObject" and key.endswith("/" + object_name):
                assert parsed.get("VersionId"), "real selected PUT must have committed"
                with (output / ("committed-" + fault + ".json")).open("x", encoding="utf-8") as stream:
                    json.dump(dict(key=key, version_id=parsed["VersionId"]), stream)
                reached.set()
                # A killed multiprocessing.Event waiter can leave notify_all
                # blocked forever in the parent. The crash window is local to
                # this service: expire it without any shared wakeup handshake.
                time.sleep(20)
                raise AssertionError("owned publisher was not stopped within original 20s bound")

        client.meta.events.register("after-call.s3.PutObject", hold_metadata_reply)
        outputs = S3PublicationService(config, S3RemoteArtifactStore(config.profile, client=client))
        app = create_app(jobs_dir=output / "jobs", s3_outputs=outputs)
        uvicorn.run(app, host="127.0.0.1", port=port, log_level="warning", access_log=False)


def verify_http(*, output, config, config_path, common, writer, replacement, tag, owner,
                publication_generations=2, graph_variant=None, cnn_variant=None, cnn_saved_lstm=False,
                graph_saved_gnn=False, graph_derived_pod=False):
    if sys.platform != "linux" or sys.version_info[:3] != (3, 8, 20):
        raise ValueError("Linux Python3.8.20 required for owned service-exit acceptance")
    if (graph_saved_gnn is not False or graph_derived_pod is not False
            or config.variant_scope in {"graph_saved_gnn", "graph_derived_pod"}):
        from tests.service.minio_field_publication_acceptance import validate_graph_variant

        validate_graph_variant(config, graph_variant, saved_gnn=graph_saved_gnn, derived_pod=graph_derived_pod)
    from tests.service.minio_multigeneration_acceptance import delivery_tip

    if type(publication_generations) is not int or publication_generations not in {2, 3}:
        raise ValueError("unsupported live publication generation scope")
    if graph_variant is not None and (config.component != "GNNTopologyModel" or config.execution_shape is not None
            or not (graph_variant in {"gat-no-pinn", "gat-fixed-pinn", "sage-no-pinn", "sage-two-vars"}
                    or graph_derived_pod and graph_variant == "sage-automatic")):
        raise ValueError("unsupported explicit graph publisher-exit variant")
    temporal = config.execution_shape == "same_grid_temporal_v1"
    cnn = config.execution_shape == "cnn_temporal_v1"
    if cnn or cnn_variant is not None or cnn_saved_lstm is not False:
        validate_variant(config, cnn_variant, saved_lstm=cnn_saved_lstm)
    if not (config.component in {"FieldSurrogate", "GNNTopologyModel"} and config.execution_shape is None
            or config.component is None and (temporal or cnn)):
        raise ValueError("service-exit currently qualifies fixed/explicit field or preset temporal only")
    jobs = output / "jobs"
    repository = ReadOnlyRunRepository(jobs / "control_plane.sqlite3")
    source_info = {}
    if cnn:
        from fastapi.testclient import TestClient

        from tests.service.s3_recovery_support import terminal

        source_body, source_data = source_request(output, cnn_variant, idempotency_key="real-service-exit-cnn-source")
        with TestClient(create_app(jobs_dir=jobs)) as api:
            submitted = api.post("/production-orders", json=source_body)
            assert submitted.status_code == 202, submitted.text
            source_id = submitted.json()["job_id"]
            source_state = terminal(api, source_id)
            assert source_state["status"] == "succeeded", source_state
            body = cnn_temporal_request(api, jobs / source_id, output, cnn_variant, saved_lstm=cnn_saved_lstm)
        data = Path(unquote(urlsplit(body["data_bindings"]["cnn.training_data"]["uri"]).path))
        source_info = dict(cnn_source_job_id=source_id, cnn_source_files=preserved(jobs / source_id),
                           cnn_source_record=repository.get_run_with_order(source_id))
    elif temporal:
        from tests.service.field_acceptance_support import temporal_request

        body, data = temporal_request(output)
    elif config.component == "GNNTopologyModel":
        from tests.service.field_acceptance_support import graph_request

        if graph_variant is None:
            body, data = graph_request(output)
        else:
            from tests.service.minio_field_publication_acceptance import variant_request

            body, data, aggregator, n_vars = variant_request(output, graph_variant, saved_gnn=graph_saved_gnn, derived_pod=graph_derived_pod)
    else:
        body, data = field_request(output)
    body.update(initialization_policy="fresh", device="cpu", idempotency_key="real-service-exit-root")
    root_count = 2 if cnn else 1
    context = multiprocessing.get_context("spawn")
    reached = context.Event()
    with socket.socket() as reservation:
        reservation.bind(("127.0.0.1", 0))
        port = reservation.getsockname()[1]
    process = context.Process(target=_serve, args=(output, config, common, writer, port, reached))
    process.start()
    try:
        with httpx.Client(base_url=f"http://127.0.0.1:{port}", trust_env=False, timeout=5) as api:
            deadline = time.monotonic() + 30
            while True:
                assert process.is_alive(), "owned HTTP service exited before readiness"
                try:
                    if api.get("/health").status_code == 200:
                        break
                except httpx.TransportError:
                    pass
                assert time.monotonic() < deadline, "owned HTTP startup exceeded original 30s bound"
                time.sleep(.1)
            preflight = api.post("/production-orders/validate", json=body)
            assert preflight.status_code == 200 and preflight.json()["submission_ready"], preflight.text
            submitted = api.post("/production-orders", json=body)
            assert submitted.status_code == 202, submitted.text
            root = submitted.json()["job_id"]
            assert reached.wait(90), api.get(f"/jobs/{root}").text
            live = repository.get_run_with_order(root)
            run = live["run"]
            assert run["status"] == "running"
            assert set(run["s3_publication"]["receipts"]) == {"model", "model_card"}
            execution = run["s3_publication_execution"]
            assert execution["state"] == "active" and execution["owner"]["identity"]["pid"] == process.pid
            denied = api.post(f"/jobs/{root}/retry", json={"idempotency_key": "still-live"})
            assert denied.status_code == 409 and len(api.get("/jobs").json()["jobs"]) == root_count, denied.text
            files = preserved(jobs / root)
            assert {"inference_metadata.json", "card.json"}.issubset(files)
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
            intent = json.loads(run["s3_publication"]["intent_json"])
            stages = StageManifestStore(jobs / root / "stages").list()
            assert stages and all(s["execution_runtime"]["executor"] == "node_process" for s in stages)
            receipt = next(s["outputs"]["inference_metadata"] for s in stages if "inference_metadata" in s["outputs"])
            assert intent["objects"]["inference_metadata"] == receipt
            if temporal or cnn or config.component == "GNNTopologyModel":
                decoder_id = "lstm" if cnn else "decoder" if temporal else "reconstruct"
                decoder = next(s for s in stages if s["node_id"] == decoder_id)
                assert decoder["outputs"]["inference_metadata"] == receipt
                metadata = json.loads((jobs / root / "inference_metadata.json").read_bytes())
                assert metadata["source_run_id"] == root
                if temporal or cnn:
                    expected_schema = (("cnn-temporal-inference-metadata-v3" if cnn_saved_lstm else
                                        "cnn-temporal-inference-metadata-v2" if cnn_variant else
                                        "cnn-temporal-inference-metadata-v1") if cnn else "temporal-field-inference-metadata-v1")
                    assert metadata["schema_version"] == expected_schema
                    assert metadata["execution_shape"] == config.execution_shape and "component" not in metadata
                    assert metadata["inference"]["state"] == "none"
                    port_name = "cnn.training_data" if cnn else "pod.snapshots"
                    binding = body["data_bindings"][port_name]
                    assert metadata["source_data"][port_name] == {
                        k: binding[k] for k in ("artifact_id", "version", "checksum")}
                    if cnn:
                        assert metadata["cnn_source"]["source_job_id"] == source_id
                        if cnn_variant or cnn_saved_lstm:
                            assert intent["schema_version"] == "s3-publication-intent-" + config.contract_version
                            assert intent["variant_scope"] == config.variant_scope
                        if cnn_variant:
                            assert metadata["cnn_source_evidence"]["structure"]["component_definition"] == source_body[
                                "recipe_snapshot"]["nodes"][0]["parameters"]["component_definition"]
                        if cnn_saved_lstm:
                            assert metadata["lstm_definition"] == body["recipe_snapshot"]["nodes"][1]["parameters"]["component_definition"]
                            assert metadata["lstm_structure"] == {"hidden_dims": [4, 3], "dropout": .2}
                else:
                    if graph_saved_gnn or graph_derived_pod:
                        from tests.service.minio_field_publication_acceptance import (
                            verify_saved_graph_description,
                        )

                        verify_saved_graph_description(metadata, body, derived_pod=graph_derived_pod)
                        assert intent["schema_version"] == "s3-publication-intent-" + config.contract_version
                        assert intent["variant_scope"] == config.variant_scope
                    else:
                        assert metadata["schema_version"] == "graph-field-inference-metadata-v1"
                    assert metadata["component"] == "GNNTopologyModel"
            partial = [r for r in inventory(owner) if r[0].startswith(config.profile.write_prefixes[0])]
            committed = json.loads((output / "committed-metadata.json").read_bytes())
            assert len(partial) == 3 and any(r[0] == committed["key"] and r[1] == committed["version_id"] for r in partial)
            pid = process.pid
            process.kill()
            process.join(timeout=10)
            assert process.exitcode == -9, "owned Linux service SIGKILL exit not observed"
            exit_code = process.exitcode
    finally:
        # Never identify other services by a name or guessed PID.
        if process.is_alive():
            process.terminate()
            process.join(timeout=5)
        if process.is_alive():
            process.kill()
            process.join(timeout=5)
        process.close()
    held_data = data.with_suffix(".unavailable")
    assert not held_data.exists()
    data.rename(held_data)
    if cnn:
        assert not source_data.with_suffix(".unavailable").exists()
        source_data.rename(source_data.with_suffix(".unavailable"))
    checks = ["real_loopback_root_preflight_submission_default_isolated_field_one_CPU_epoch",
              "real_metadata_PUT_committed_before_receipt_live_Run_bound_to_service_PID",
              "live_HTTP_retry409_no_new_Run_then_owned_service_SIGKILL_observed"]
    with _unavailable_cnn_source(output, source_info), delivery_tip(
            output=output, config=config, common=common, credentials=replacement, owner=owner,
            root=root, files=files, partial=partial, root_count=root_count,
            enabled=publication_generations == 3) as middle, publication_api(
                output, config_path, config.sha256, replacement) as api:
        tip = middle["job_id"] if middle else root
        expected_ancestors = [tip, root] if middle else [root]
        expected_count = root_count + (1 if middle else 0)
        retained_versions = middle["versions"] if middle else partial
        failed = api.get(f"/jobs/{root}").json()
        assert failed["status"] == "failed", failed
        stopped = repository.get_run_with_order(root)
        assert stopped["run"]["s3_publication_settlement"]["stop_confirmed"] is True
        assert stopped["run"]["s3_publication_execution"]["outcome"] == "process_exit"
        assert stopped["run"]["s3_publication_execution"]["binding"] == execution["binding"]
        assert stopped["run"]["s3_publication"]["intent_json"] == run["s3_publication"]["intent_json"]
        if middle:
            assert stopped == middle["stopped_root"] and failed == middle["failed_root"]
            stopped_middle = repository.get_run_with_order(tip)
            assert stopped_middle["run"]["status"] == "failed"
            assert stopped_middle["run"]["s3_publication_settlement"]["stop_confirmed"] is True
            assert stopped_middle["run"]["s3_publication_execution"]["outcome"] == "process_exit"
            assert stopped_middle["run"]["s3_publication_execution"]["binding"] == middle["active_binding"]
        for role in ("model", "inference_metadata"):
            asset = jobs / root / intent["objects"][role]["path"]
            held = asset.with_name(asset.name + ".test-held")
            assert not held.exists()
            asset.rename(held)
            try:
                denied = api.post(f"/jobs/{tip}/retry", json={"idempotency_key": "missing-" + role})
                assert denied.status_code == 409 and len(api.get("/jobs").json()["jobs"]) == expected_count, denied.text
                assert [r for r in inventory(owner) if r[0].startswith(config.profile.write_prefixes[0])] == retained_versions
            finally:
                held.rename(asset)
        assert repository.get_run_with_order(root) == stopped and preserved(jobs / root) == files
        response = api.post(f"/jobs/{tip}/retry", json={"idempotency_key": "only-publication"})
        assert response.status_code == 202, response.text
        child = response.json()["job_id"]
        succeeded = _wait(api, child)
        assert succeeded["status"] == "succeeded" and succeeded["publication"]["publication_only"], succeeded
        assert succeeded["publication"]["source_run_id"] == root
        assert set(succeeded["publication"]["objects"]) == {"model", "model_card", "inference_metadata", "manifest"}
        assert succeeded["summary"] == failed["summary"] and succeeded["acceptance"] == failed["acceptance"]
        child_run = repository.get_run_with_order(child)["run"]
        assert child_run["attempt"] == publication_generations
        assert [a["run_id"] for a in child_run["s3_publication_retry"]["ancestors"]] == expected_ancestors
        assert child_run["s3_publication"]["intent_json"] == run["s3_publication"]["intent_json"]
        assert not data.exists() and not (jobs / child / "onnx").exists()
        if cnn:
            assert not source_data.exists() and not (jobs / source_id).exists()
        assert not (jobs / child / "inference_metadata.json").exists()
        assert not StageManifestStore(jobs / child / "stages").list()
        assert not [e for e in api.get(f"/jobs/{child}/events").json() if e["event"] == "epoch"]
        replay = api.post(f"/jobs/{tip}/retry", json={"idempotency_key": "only-publication"})
        assert replay.status_code == 202 and replay.json()["job_id"] == child and replay.json()["idempotent_replay"]
        assert len(api.get("/jobs").json()["jobs"]) == expected_count + 1
        assert repository.get_run_with_order(root) == stopped and preserved(jobs / root) == files
        with S3RemoteArtifactStore.connect(config.profile, **replacement) as store:
            for role, receipt in succeeded["publication"]["objects"].items():
                with store.open_reader(receipt["uri"]) as stream:
                    payload = stream.read()
                assert len(payload) == receipt["size_bytes"]
                assert "sha256:" + hashlib.sha256(payload).hexdigest() == receipt["checksum"]
                if role != "manifest":
                    assert payload == (jobs / root / intent["objects"][role]["path"]).read_bytes()
                    if role == "model" and graph_variant is not None:
                        from tests.service.minio_field_publication_acceptance import (
                            verify_graph_export,
                        )

                        verify_graph_export(payload, jobs / root, aggregator=aggregator, n_vars=n_vars, saved_gnn=(graph_saved_gnn or graph_derived_pod), derived_pod=graph_derived_pod)
                    if role == "inference_metadata" and graph_variant == "sage-two-vars":
                        description = json.loads(payload)
                        assert description["variables"]["outputs"] == ["pressure", "temperature"]
                        assert description["variables"]["output_units"] == ["Pa", "K"]
                        assert description["topology"]["layout"] == "node_major_variable_minor"
                        assert description["inference"]["outputs"] == [{"name": "field", "dtype": "float32", "shape": ["batch", 16]}]
                else:
                    manifest = json.loads(payload)
                    assert manifest["schema_version"] == "s3-run-manifest-" + config.contract_version
                    if cnn_variant or cnn_saved_lstm or graph_saved_gnn or graph_derived_pod:
                        assert manifest["variant_scope"] == config.variant_scope
                    if temporal or cnn:
                        assert manifest["execution_shape"] == config.execution_shape and "component" not in manifest
                    else:
                        assert manifest["component"] == config.component
        final = [r for r in inventory(owner) if r[0].startswith(config.profile.write_prefixes[0])]
        assert len(final) == 4 and all(row in final for row in partial)
        if middle:
            assert final == retained_versions and repository.get_run_with_order(tip) == stopped_middle
            assert not StageManifestStore(jobs / tip / "stages").list()
            assert not (jobs / tip / "onnx").exists() and not (jobs / tip / "inference_metadata.json").exists()
            assert not [e for e in api.get(f"/jobs/{tip}/events").json() if e["event"] == "epoch"]
            checks.append("two_actual_publisher_exits_three_Run_chain_original_budget_and_all_fixed_versions_reused")
        assert api.get(f"/jobs/{root}").json() == failed
        checks.extend(["independent_serve_startup_closes_only_actual_stopped_registered_publisher",
                       "missing_original_model_or_metadata_retry409_partial_remote_versions_unchanged",
                       "new_Run_only_publication_no_training_input_no_epoch_stages_or_reexport",
                       "original_source_receipt_bytes_results_ancestor_and_budget_preserved",
                       "full_fixed_version_read_hash_size_original_bytes_partial_version_reuse_idempotence"])
        if config.component == "GNNTopologyModel":
            checks.append("original_GNN_checkpoint_reconstruct_receipt_and_" + config.contract_version + "_field_identity_preserved")
        if graph_variant is not None:
            checks.append("actual_" + ("derived_pod_saved" if graph_derived_pod else "saved" if graph_saved_gnn else "preset") + "_graph_checkpoint_and_remote_ONNX_batch1_2_4_numerical_match")
        if temporal:
            checks.append("original_temporal_progress_decoder_receipt_v3_identity_data_binding_and_no_external_state_preserved")
        if cnn:
            checks.append("original_CNN_progress_lstm_receipt_" + config.contract_version +
                          "_identity_preserved_source_and_both_inputs_unavailable")
    source_evidence = ({k: source_info[k] for k in ("cnn_source_job_id", "cnn_source_files")} if cnn else {})
    if cnn:
        source_evidence["cnn_source_training_epochs"] = 1
    return dict(checks=checks, root_job_id=root, retry_job_id=child, training_executed=True, training_epochs=1,
        publication_generations=publication_generations, middle_generation=middle,
        retry_training_executed=False, algorithm_http_verified=True,
        http_transport="root_real_loopback_unmodified_app_with_external_SDK_pause_retry_real_serve_CLI",
        failed_run=failed, succeeded_run=succeeded, original_files=files, committed_metadata=committed,
        partial_versions=partial, service_exit=dict(pid=pid, exit_code=exit_code, active_binding=execution["binding"]),
        lost_reply_mode="real metadata commit/SDK result paused;owned service SIGKILL before receipt persisted;not physical network loss",
        stop_scope="registered synchronous publisher process during active publication;not training-in-progress or arbitrary descendants", **source_evidence,
        **({"graph_variant": graph_variant, "verified_graph": dict(aggregator=aggregator, n_heads=1 if (graph_saved_gnn or graph_derived_pod) and aggregator == "sage" else 2,
            n_vars=n_vars, fixed_pinn=graph_variant == "gat-fixed-pinn", onnx_batches=[1, 2, 4])}
           if graph_variant is not None else {}))
