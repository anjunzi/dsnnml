"""Explicit real field/temporal output qualification; never pytest collection.

One new synthetic source/Run, default isolated nodes, actual versioned MinIO
commits. Only the successful metadata SDK reply is discarded, after revoking
this newly scoped session. No physical outage, old task mutation or deployment.
"""

import hashlib
import json
import sys
from contextlib import closing

import onnx  # noqa: F401 -- native import ordering
from botocore.exceptions import ConnectionClosedError
from fastapi.testclient import TestClient

from dsnnml.service.app import create_app
from dsnnml.service.order_repository import ProductionOrderRepository
from dsnnml.service.s3_artifact_store import S3RemoteArtifactStore
from dsnnml.service.s3_publication_service import S3PublicationService
from dsnnml.service.stage_manifest import StageManifestStore
from scripts.verify_minio_publication import ENDPOINT, inventory, revoke, sdk
from tests.service.field_acceptance_support import field_request, graph_request, temporal_request
from tests.service.minio_publication_acceptance import preserved, publication_api
from tests.service.s3_recovery_support import terminal


def validate_graph_variant(config, graph_variant, *, saved_gnn=False, derived_pod=False):
    if (type(saved_gnn) is not bool or type(derived_pod) is not bool or saved_gnn and derived_pod
            or config.component != "GNNTopologyModel"
            or config.execution_shape is not None
            or config.contract_version != ("v8" if derived_pod else "v7" if saved_gnn else "v2")
            or config.variant_scope != ("graph_derived_pod" if derived_pod else "graph_saved_gnn" if saved_gnn else None)
            or not (graph_variant in ("gat-no-pinn", "gat-fixed-pinn", "sage-no-pinn", "sage-two-vars")
                    or derived_pod and graph_variant == "sage-automatic")):
        raise ValueError("GNN acceptance selection differs from explicit configuration scope")


def verify_saved_graph_description(description, body, *, derived_pod=False):
    from dsnnml.domain.gnn_architecture import STRUCTURAL_FIELDS, validate_gnn_definition

    definition = next(n["parameters"]["component_definition"] for n in body["recipe_snapshot"]["nodes"]
                      if n["component"] == "GNNTopologyModel")
    assert description["schema_version"] == ("graph-field-inference-metadata-v3" if derived_pod else "graph-field-inference-metadata-v2")
    assert description["gnn_definition"] == validate_gnn_definition(definition)
    assert description["gnn_structure"] == {k: definition["architecture"][k] for k in STRUCTURAL_FIELDS}
    assert description["pod"]["field_dim"] == description["inference"]["outputs"][0]["shape"][1]
    if derived_pod:
        from dsnnml.domain.algorithm_definition import validate_algorithm_definition

        pod = next(n["parameters"]["component_definition"] for n in body["recipe_snapshot"]["nodes"]
                   if n["component"] == "PODReducer")
        assert description["pod_definition"] == validate_algorithm_definition(pod)
        actual = description["pod_configuration"]
        assert actual["n_modes"] == description["pod"]["n_modes"]
        assert actual["field_dim"] == description["pod"]["field_dim"]
        assert actual["field_variables"] == description["variables"]["outputs"]
        if pod["configuration"]["n_modes"] is not None:
            assert actual["n_modes"] == pod["configuration"]["n_modes"]


def variant_request(output, graph_variant, *, saved_gnn=False, derived_pod=False):
    """One shared synthetic recipe; saved definition is an explicit separate scope."""
    if (type(saved_gnn) is not bool or type(derived_pod) is not bool or saved_gnn and derived_pod
            or not (graph_variant in {"gat-no-pinn", "gat-fixed-pinn", "sage-no-pinn", "sage-two-vars"}
                    or derived_pod and graph_variant == "sage-automatic")):
        raise ValueError("unsupported explicit graph acceptance variant")
    body, data = graph_request(output)
    graph = body["recipe_snapshot"]
    network = next(n for n in graph["nodes"] if n["component"] == "GNNTopologyModel")
    aggregator = "sage" if graph_variant.startswith("sage-") else "gat"
    n_vars = 2 if graph_variant == "sage-two-vars" else 1
    network["parameters"].update(aggregator=aggregator, n_heads=2)
    if graph_variant != "gat-fixed-pinn":
        graph["nodes"] = [n for n in graph["nodes"] if n["component"] != "PINNConstraint"]
        body["acceptance_criteria"] = [c for c in body["acceptance_criteria"] if c["metric"] in {"r2", "relative_l2"}]
    if n_vars == 2:
        import numpy as np

        with np.load(data, allow_pickle=False) as archive:
            conditions, fields = archive["conditions"].copy(), archive["fields"].copy()
        assert fields.shape == (12, 8)
        expanded = np.stack([fields, fields * .2 + 3], axis=-1).reshape(12, 16)
        np.savez_compressed(data, conditions=conditions, fields=expanded)
        network["parameters"].update(n_vars=2, field_variables=["pressure", "temperature"])
        checksum = "sha256:" + hashlib.sha256(data.read_bytes()).hexdigest()
        for ref in body["data_bindings"].values():
            ref.update(artifact_id="synthetic-field-two-vars", version="var01-two-vars-v1", checksum=checksum)
            ref["metadata"].update(field_columns=16, variable_units={"pressure": "Pa", "temperature": "K"})
    if saved_gnn or derived_pod:
        from dsnnml.domain.gnn_architecture import STRUCTURAL_FIELDS, validate_gnn_definition
        from tests.domain.gnn_sample import draft

        for key in STRUCTURAL_FIELDS:
            network["parameters"].pop(key, None)
        network["parameters"]["component_definition"] = validate_gnn_definition(draft(aggregator), require_digest=False)
    if derived_pod:
        from dsnnml.domain.algorithm_definition import validate_algorithm_definition
        from tests.domain.algorithm_sample import draft as pod_draft

        pod = next(n for n in graph["nodes"] if n["component"] == "PODReducer")
        definition = pod_draft("PODReducer")
        definition["configuration"].update(n_modes=None if graph_variant == "sage-automatic" else 2,
                                           energy_threshold=.99)
        pod["parameters"] = {"component_definition": validate_algorithm_definition(definition, require_digest=False)}
    return body, data, aggregator, n_vars


def verify_http(*, output, config, config_path, common, writer, replacement, tag, owner, graph_variant=None,
                graph_saved_gnn=False, graph_derived_pod=False):
    if sys.platform != "linux" or sys.version_info[:3] != (3, 8, 20):
        raise ValueError("Linux Python3.8.20 only; Windows normal HTTP remains pending")
    if (graph_saved_gnn is not False or graph_derived_pod is not False
            or config.variant_scope in {"graph_saved_gnn", "graph_derived_pod"}):
        validate_graph_variant(config, graph_variant, saved_gnn=graph_saved_gnn, derived_pod=graph_derived_pod)
    temporal = config.execution_shape == "same_grid_temporal_v1" and config.component is None
    if not temporal and config.component not in {"FieldSurrogate", "GNNTopologyModel"}:
        raise ValueError("explicit v2 field component or v3 temporal execution shape required")
    if graph_variant is not None and (temporal or config.component != "GNNTopologyModel"):
        raise ValueError("unsupported explicit graph acceptance variant")
    jobs = output / "jobs"
    if graph_variant is not None:
        body, data, aggregator, n_vars = variant_request(output, graph_variant, saved_gnn=graph_saved_gnn, derived_pod=graph_derived_pod)
    else:
        request = temporal_request if temporal else field_request if config.component == "FieldSurrogate" else graph_request
        body, data = request(output)
    body["idempotency_key"] = "real-field-output-root"
    repository = ProductionOrderRepository(jobs)
    committed, checks = [], []
    with closing(sdk(common, writer)) as client:
        def lose_metadata_reply(model, parsed, context, **_):
            key = context.get("s3_redirect", {}).get("params", {}).get("Key", "")
            if model.name == "PutObject" and key.endswith("/inference_metadata.json") and not committed:
                assert parsed.get("VersionId"), "metadata PUT did not commit"
                committed.append(dict(key=key, version_id=parsed["VersionId"]))
                revoke(config.profile, writer, tag)
                raise ConnectionClosedError(endpoint_url=ENDPOINT)

        client.meta.events.register("after-call.s3.PutObject", lose_metadata_reply)
        outputs = S3PublicationService(config, S3RemoteArtifactStore(config.profile, client=client))
        with TestClient(create_app(jobs_dir=jobs, s3_outputs=outputs)) as api:
            response = api.post("/production-orders/validate", json=body)
            assert response.status_code == 200 and response.json()["submission_ready"], response.text
            response = api.post("/production-orders", json=body)
            assert response.status_code == 202, response.text
            root = response.json()["job_id"]
            failed = terminal(api, root)
            assert committed and failed["status"] == "failed", failed
            assert failed["publication"]["status"] == "failed"
            assert set(failed["publication"]["objects"]) == {"model", "model_card"}
            original = repository.get_run_with_order(root)
            before = preserved(jobs / root)
            assert "inference_metadata.json" in before and any("checkpoint" in p for p in before)
            stages = StageManifestStore(jobs / root / "stages").list()
            assert all(s["execution_runtime"]["executor"] == "node_process" for s in stages)
            receipt = next(s["outputs"]["inference_metadata"] for s in stages if "inference_metadata" in s["outputs"])
            assert json.loads(original["run"]["s3_publication"]["intent_json"])["objects"]["inference_metadata"] == receipt
            denied = api.post(f"/jobs/{root}/retry", json={"idempotency_key": "revoked-field-output"})
            assert denied.status_code == 409 and len(api.get("/jobs").json()["jobs"]) == 1, denied.text
            assert repository.get_run_with_order(root) == original and preserved(jobs / root) == before
            checks.extend(["real_metadata_put_then_self_revocation_retains_model_and_card_receipts",
                           "revoked_output_retry409_no_new_run_or_original_changes",
                           "default_isolated_node_original_metadata_receipt_matches_frozen_intent"])
        client.meta.events.unregister("after-call.s3.PutObject", lose_metadata_reply)
    partial = [r for r in inventory(owner) if r[0].startswith(config.profile.write_prefixes[0])]
    assert len(partial) == 3 and any(r[0] == committed[0]["key"] and r[1] == committed[0]["version_id"] for r in partial)
    data.rename(data.with_suffix(".unavailable"))
    with publication_api(output, config_path, config.sha256, replacement) as api:
        response = api.post(f"/jobs/{root}/retry", json={"idempotency_key": "field-only-publication"})
        assert response.status_code == 202, response.text
        child = response.json()["job_id"]
        succeeded = terminal(api, child)
        assert succeeded["status"] == "succeeded" and succeeded["publication"]["publication_only"], succeeded
        assert succeeded["publication"]["source_run_id"] == root
        assert set(succeeded["publication"]["objects"]) == {"model", "model_card", "inference_metadata", "manifest"}
        assert succeeded["acceptance"] == failed["acceptance"] and succeeded["summary"] == failed["summary"]
        assert not data.exists() and preserved(jobs / root) == before
        assert repository.get_run_with_order(root) == original and api.get(f"/jobs/{root}").json() == failed
        assert not StageManifestStore(jobs / child / "stages").list()
        assert not (jobs / child / "inference_metadata.json").exists() and not (jobs / child / "onnx").exists()
        assert not [e for e in api.get(f"/jobs/{child}/events").json() if e["event"] == "epoch"]
        retry_record = repository.get_run_with_order(child)
        assert retry_record["run"]["s3_publication"]["intent_json"] == original["run"]["s3_publication"]["intent_json"]
        replay = api.post(f"/jobs/{root}/retry", json={"idempotency_key": "field-only-publication"})
        assert replay.status_code == 202 and replay.json()["job_id"] == child and replay.json()["idempotent_replay"]
        assert len(api.get("/jobs").json()["jobs"]) == 2
        for route in ("/jobs", "/production-orders", "/production-orders/" + succeeded["order_id"]):
            response = api.get(route)
            assert response.status_code == 200
            assert all(value not in response.text for value in [*writer.values(), *replacement.values(), "intent_json"])
        with S3RemoteArtifactStore.connect(config.profile, **replacement) as store:
            for role, receipt in succeeded["publication"]["objects"].items():
                with store.open_reader(receipt["uri"]) as stream:
                    payload = stream.read()
                assert len(payload) == receipt["size_bytes"]
                assert "sha256:" + hashlib.sha256(payload).hexdigest() == receipt["checksum"]
                if role == "model" and graph_variant is not None:
                    verify_graph_export(payload, jobs / root, aggregator=aggregator, n_vars=n_vars, saved_gnn=(graph_saved_gnn or graph_derived_pod), derived_pod=graph_derived_pod)
                    checks.append("actual_" + ("derived_pod_saved" if graph_derived_pod else "saved" if graph_saved_gnn else "preset") + "_graph_checkpoint_and_remote_ONNX_batch1_2_4_numerical_match")
                elif role == "model_card":
                    assert payload == (jobs / root / "card.json").read_bytes()
                elif role == "inference_metadata":
                    assert payload == (jobs / root / "inference_metadata.json").read_bytes()
                    description = json.loads(payload)
                    assert description["source_run_id"] == root
                    if temporal:
                        assert description["schema_version"] == "temporal-field-inference-metadata-v1"
                        assert description["execution_shape"] == "same_grid_temporal_v1" and "component" not in description
                        assert description["inference"]["state"] == "none"
                        binding = body["data_bindings"]["pod.snapshots"]
                        assert description["source_data"]["pod.snapshots"] == {
                            k: binding[k] for k in ("artifact_id", "version", "checksum")}
                    else:
                        assert description["component"] == config.component
                        if graph_saved_gnn or graph_derived_pod:
                            verify_saved_graph_description(description, body, derived_pod=graph_derived_pod)
                        if graph_variant == "sage-two-vars":
                            assert description["variables"]["outputs"] == ["pressure", "temperature"]
                            assert description["variables"]["output_units"] == ["Pa", "K"]
                            assert description["topology"]["layout"] == "node_major_variable_minor"
                            assert description["inference"]["outputs"] == [{"name": "field", "dtype": "float32", "shape": ["batch", 16]}]
                elif role == "manifest":
                    manifest = json.loads(payload)
                    if temporal:
                        assert manifest["schema_version"] == "s3-run-manifest-v3"
                        assert manifest["execution_shape"] == "same_grid_temporal_v1" and "component" not in manifest
                    else:
                        assert manifest["schema_version"] == "s3-run-manifest-" + config.contract_version and manifest["component"] == config.component
                        if graph_saved_gnn or graph_derived_pod:
                            assert manifest["variant_scope"] == config.variant_scope
        final = [r for r in inventory(owner) if r[0].startswith(config.profile.write_prefixes[0])]
        assert len(final) == 4 and all(row in final for row in partial)
        checks.extend(["real_serve_new_run_only_publishes_without_source_or_new_stages",
                       "original_intent_budget_ancestor_results_and_all_local_files_preserved",
                       "four_fixed_version_roles_full_read_hash_size_and_metadata_identity_verified",
                       "committed_metadata_version_reused_no_duplicate_version_and_idempotent_retry"])
    return dict(checks=checks, root_job_id=root, retry_job_id=child, training_executed=True, training_epochs=1,
                retry_training_executed=False, algorithm_http_verified=True,
                http_transport="root_TestClient_default_node_process_retry_real_loopback_CLI",
                failed_run=failed, succeeded_run=succeeded, original_files=before,
                committed_metadata=committed[0],
                **({"graph_variant": graph_variant, "verified_graph": dict(aggregator=aggregator, n_heads=1 if (graph_saved_gnn or graph_derived_pod) and aggregator == "sage" else 2,
                    n_vars=n_vars, fixed_pinn=graph_variant == "gat-fixed-pinn", onnx_batches=[1, 2, 4])} if graph_variant is not None else {}))


def verify_graph_export(model_bytes, root, *, aggregator, n_vars, saved_gnn=False, derived_pod=False):
    """Compare the actual remote model to this trusted synthetic training state."""
    import numpy as np
    import onnxruntime as ort
    import torch

    from dsnnml.models.gnn_designed import gnn_config_from_snapshot
    from dsnnml.models.gnn_topology import GNNTopologyModel
    from dsnnml.models.reduction import PODReducer, PODReducerConfig

    payload = torch.load(root / "checkpoints/network-gnn.pt", map_location="cpu", weights_only=True)
    config = gnn_config_from_snapshot(payload["config"])
    assert ("component_definition" in payload["config"]) is saved_gnn
    assert config.aggregator == aggregator and config.n_heads == (1 if saved_gnn and aggregator == "sage" else 2) and config.n_vars == n_vars
    if derived_pod:
        from dsnnml.domain.algorithm_definition import validate_algorithm_definition

        original = torch.load(root / "checkpoints/pod-pod.pt", map_location="cpu", weights_only=True)
        definition = validate_algorithm_definition(original["component_definition"])
        description = json.loads((root / "inference_metadata.json").read_bytes())
        assert description["pod_definition"] == definition
        assert payload["pod"]["component_definition"] == definition
        assert description["pod_configuration"] == payload["pod"]["config"]
        assert original["config"] == payload["pod"]["config"]
        for key in ("basis", "field_mean"):
            assert torch.equal(original["state_dict"][key], payload["pod"]["state_dict"][key])
    pod = PODReducer(PODReducerConfig(**payload["pod"]["config"]))
    pod.load_state_dict(payload["pod"]["state_dict"])
    model = GNNTopologyModel(config).attach_pod(pod).eval()
    model.load_state_dict(payload["state_dict"])
    options = ort.SessionOptions()
    options.intra_op_num_threads = options.inter_op_num_threads = 1
    session = ort.InferenceSession(model_bytes, sess_options=options, providers=["CPUExecutionProvider"])
    values = np.array([[.1, .2, .3, .4], [.3, -.1, .1, .5], [.4, .5, .2, .1], [.2, .1, -.1, .6]], dtype=np.float32)
    for batch in (1, 2, 4):
        with torch.no_grad():
            expected = model.reconstruct(torch.from_numpy(values[:batch])).numpy()
        actual = session.run(["field"], {"cond": values[:batch]})[0]
        assert actual.shape == (batch, 8 * n_vars)
        np.testing.assert_allclose(actual, expected, rtol=1e-5, atol=1e-6)
