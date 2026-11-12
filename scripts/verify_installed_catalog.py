"""Read-only API smoke from an isolated wheel install; never submit training.

Uses the caller's dependencies, so this is not clean dependency bootstrap proof.
Run with Python -I and explicit absolute --installed/--source/--wheel paths.
"""

import argparse
import hashlib
import json
import sys
import tempfile
from pathlib import Path
from runpy import run_path


def verify_current_contracts(client, source):
    """Observe current public contracts; no submit/retry/retrain calls."""
    schema = client.get("/openapi.json").json()
    for suffix, media in (("model", "application/octet-stream"), ("bundle", "application/zip"),
                          ("fmu", "application/zip"), ("logs", "text/event-stream")):
        responses = schema["paths"]["/jobs/{job_id}/" + suffix]["get"]["responses"]
        assert set(responses["200"]["content"]) == {media}, suffix
        value = responses["200"]["content"][media]["schema"]
        assert value["type"] == "string", suffix
        assert value.get("format") == (None if suffix == "logs" else "binary"), suffix
        assert set(responses["404"]["content"]) == {"application/json"}, suffix
        missing = client.get("/jobs/nonexistent/" + suffix)
        assert missing.status_code == 404 and missing.headers["content-type"] == "application/json"
        assert missing.json()["error"]["code"] == "JOB_NOT_FOUND"
    for name, field in (("ProductionOrderSubmit", "training_control"), ("RetrainRequest", "initialization_policy")):
        description = schema["components"]["schemas"][name]["properties"][field]["description"]
        assert all(term in description for term in ("完整epoch", "仅交付", "资格", "同根剩余预算")), name
        assert "尚未开放" not in description, name
    control_response = client.get("/capabilities/cnn-training-control")
    assert control_response.status_code == 200, control_response.text
    control = control_response.json()
    assert all(control[key] is False for key in ("submission_supported", "retry_supported", "retraining_supported"))
    for endpoint in ("/model-architectures/infer-shapes", "/model-graphs/infer-shapes", "/production-orders/validate"):
        assert "post" in schema["paths"][endpoint], endpoint
    response = client.get("/capabilities/cnn-tpe-multi")
    assert response.status_code == 200, response.text
    multi = response.json()
    assert multi["training_submission_supported"] is multi["failure_retry_supported"] is True
    for key in ("training_submission_enabled", "failure_retry_enabled", "data_directories_configured",
                "runtime_checked", "automatic_restart_supported", "standalone_preflight_supported"):
        assert multi[key] is False, key
    assert multi["retry_scope"] == "closed_training_preparation_or_delivery_failure_lineage"
    assert multi["submission_endpoint"] == "/cnn/tpe/multi/orders"
    assert multi["retry_endpoint_template"] == "/cnn/tpe/multi/jobs/{job_id}/retry"
    for endpoint in (multi["submission_endpoint"], multi["retry_endpoint_template"]):
        assert "post" in schema["paths"][endpoint], endpoint
    assert all(p.get("description_zh") for p in multi["parameter_schema"]["properties"].values())
    response = client.get("/capabilities/cnn-temporal")
    assert response.status_code == 200, response.text
    parameters = response.json()["graph_contract"]["nodes"]["LSTMBlackbox"]["parameters_schema"]
    definition = parameters["properties"]["component_definition"]
    widths = definition["properties"]["architecture"]["properties"]["hidden_dims"]
    assert widths["maxItems"] == 4 and widths["items"]["maximum"] == 512
    assert definition["description_zh"] and "default" not in definition
    assert {tuple(item["not"]["required"]) for item in parameters["allOf"]} == {
        ("component_definition", "hidden_dims"), ("component_definition", "dropout")}
    shape_files = sorted((source / "examples/api_integration").glob("*shape_request.json"))
    assert len(shape_files) == 36, "review the shipped shape coverage when adding/removing examples"
    for path in shape_files:
        body = json.loads(path.read_text(encoding="utf-8"))
        endpoint = "/model-graphs/infer-shapes" if "graph" in body else "/model-architectures/infer-shapes"
        response = client.post(endpoint, json=body)
        assert response.status_code == 200, (path.name, response.text)
        report = response.json()
        assert report["valid"] and report["output_shapes"] and not report["error_items"], (path.name, report)
        assert not report["side_effects"] and not report["dispatch_authorized"], path.name
        assert report["request_sha256"], path.name
        if "source_bindings" in report:
            assert all(not value["weights_verified"] for value in report["source_bindings"].values()), path.name
    # Rebase ONLY verified sample URIs via the existing preparation utility.
    # The active dsnnml package is already imported from the isolated install.
    collect = run_path(str(source / "scripts/prepare_sample_data.py"))["collect"]
    orders = [entry for entry in collect(source / "sample_data") if entry["kind"] == "production_order"]
    assert len(orders) == 16, "review the shipped production-preflight coverage when samples change"
    assets = {path for entry in orders for path in entry["assets"].values()}
    before = {path: hashlib.sha256(path.read_bytes()).hexdigest() for path in assets | set(shape_files)}
    for entry in orders:
        response = client.post("/production-orders/validate", json=entry["body"])
        assert response.status_code == 200, (entry["path"].name, response.text)
        report = response.json()
        assert report["valid"] and report["submission_ready"], report
        assert report["execution_shape"] == entry["execution_shape"], report
        shape = report["shape_validation"]
        assert shape["status"] == "passed" and shape["report"]["valid"] and shape["report"]["output_shapes"], shape
        assert not shape["side_effects"] and not shape["dispatch_authorized"], shape
    assert before == {path: hashlib.sha256(path.read_bytes()).hexdigest() for path in before}
    assert client.get("/jobs").json()["jobs"] == []
    assert client.get("/production-orders").json()["orders"] == []
    return {"shape_examples_checked": len(shape_files), "production_preflight_examples_checked": len(orders),
            "production_preflight_verified": True, "multi_tpe_capabilities_verified": True,
            "saved_lstm_combination_schema_verified": True,
            "download_and_sse_contracts_verified": True, "control_recovery_descriptions_verified": True}


def main():
    if not __debug__:
        raise ValueError("API acceptance requires assertions; do not run with -O")
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("installed", "source", "wheel"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--report", type=Path)
    args = parser.parse_args()
    installed, source, wheel = (p.resolve() for p in (args.installed, args.source, args.wheel))
    # Explicit file loading also works under -I without putting source on sys.path.
    audit = run_path(str(Path(__file__).with_name("audit_wheel_identity.py")))["audit"]
    identity = audit(source, wheel, installed)
    sys.path.insert(0, str(installed))
    context_tools = run_path(str(Path(__file__).with_name("audit_execution_context.py")))
    before = context_tools["snapshot"](source)
    from fastapi.testclient import TestClient

    import dsnnml
    from dsnnml.service.app import create_app

    assert Path(dsnnml.__file__).resolve().parent == installed / "dsnnml"
    public = json.loads((source / "contracts/dataset-contracts.json").read_text("utf-8"))
    with tempfile.TemporaryDirectory(prefix="dsnnml-installed-catalog-") as directory:
        with TestClient(create_app(jobs_dir=Path(directory) / "jobs")) as client:
            for url in ("/openapi.json", "/capabilities/components", "/capabilities/cnn-temporal"):
                response = client.get(url)
                assert response.status_code == 200, (url, response.text)
            schema = client.get("/openapi.json").json()
            seeded_response = client.get("/capabilities/cnn-tpe-seeded")
            assert seeded_response.status_code == 200
            seeded = seeded_response.json()
            assert seeded["training_submission_supported"] is True
            assert seeded["failure_retry_supported"] is True
            for key in ("training_submission_enabled", "failure_retry_enabled",
                        "runtime_checked", "automatic_restart_supported"):
                assert seeded[key] is False, key
            assert seeded["retry_scope"] == "closed_training_preparation_or_delivery_failure_lineage"
            assert "repetitions" in seeded["parameter_schema"]["required"]
            assert all(p.get("description_zh") for p in
                       seeded["parameter_schema"]["properties"].values())
            for endpoint in (seeded["submission_endpoint"], seeded["retry_endpoint_template"]):
                assert "post" in schema["paths"][endpoint], endpoint
            single = client.get("/capabilities/cnn-tpe").json()
            assert "repetitions" not in single["parameter_schema"]["properties"]
            for endpoint in ("/jobs/{job_id}/sac-candidates", "/jobs/{job_id}/sac-candidates/validate",
                             "/jobs/{job_id}/retry/validate", "/jobs/{job_id}/retry"):
                assert "post" in schema["paths"][endpoint], endpoint
            candidate = schema["components"]["schemas"]["SACCandidateSubmit"]
            assert candidate["additionalProperties"] is False
            assert set(candidate["required"]) == {"schema_version", "environment", "parameters", "idempotency_key"}
            parameters = schema["components"]["schemas"]["SACCandidateParameters"]
            required = {"episodes", "horizon", "batch_size", "lr", "seed"}
            assert parameters["additionalProperties"] is False
            assert set(parameters["properties"]) == required | {"checkpoint_interval_steps"}
            assert set(parameters["required"]) == required
            interval = parameters["properties"]["checkpoint_interval_steps"]
            # FastAPI may omit null defaults from OpenAPI; verify the model's
            # actual default separately instead of requiring serialized null.
            from dsnnml.service.schemas import SACCandidateParameters
            assert SACCandidateParameters.model_fields["checkpoint_interval_steps"].default is None
            assert interval.get("default") is None
            assert {"type": "integer", "minimum": 0} in interval["anyOf"]
            assert {"type": "null"} in interval["anyOf"]
            response = client.get("/capabilities/dataset-contracts")
            assert response.status_code == 200
            assert response.json()["contracts"] == public["contracts"]
            designs = client.get("/capabilities/component-designs").json()["definitions"]
            sac = next(item for item in designs if item["base_component"] == "SACAgent")
            assert sac["production_training_supported"] is True
            assert sac["execution_parameter"] == "recipe_snapshot.nodes[].parameters.component_definition"
            draft = json.loads((source / "contracts/examples/sac-component-definition.json").read_text("utf-8"))
            validated = client.post("/component-definitions/validate", json={"definition": draft})
            assert validated.status_code == 200 and validated.json()["valid"]
            planned = client.post("/component-definitions/sac/plan", json={
                "definition": validated.json()["definition"], "state_dim": 2, "action_dim": 1})
            assert planned.status_code == 200 and planned.json()["valid"]
            assert planned.json()["production_training_supported"] is True
            assert planned.json()["plan"]["optimizer_parameter_count"] == 3653
            assert client.get("/jobs").json()["jobs"] == []
            current = verify_current_contracts(client, source)
    for name, module in list(sys.modules.items()):
        if name == "dsnnml" or name.startswith("dsnnml."):
            filename = getattr(module, "__file__", None)
            if filename:
                Path(filename).resolve().relative_to(installed)
    after = context_tools["snapshot"](source)
    context_tools["require_unchanged"](before, after)
    if audit(source, wheel, installed) != identity:
        raise ValueError("package identity changed during acceptance")
    result = {"python": sys.version.split()[0], "package_path": dsnnml.__file__,
                      "members_verified": identity["file_count"],
                      "package_manifest_sha256": identity["package_manifest_sha256"],
                      "training_submitted": False, "sac_candidate_schema_verified": True,
                      "seeded_tpe_capabilities_verified": True,
                      **current,
                      "wheel_sha256": hashlib.sha256(wheel.read_bytes()).hexdigest(),
                      "execution_context": before,
                      "before_after_context_matched": True}
    if args.report:
        context_tools["write_report"](args.report, result)
    print(json.dumps({key: value for key, value in result.items() if key != "execution_context"},
                     indent=2))


if __name__ == "__main__":
    main()
