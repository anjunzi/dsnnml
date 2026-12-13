"""Audit shipped samples or materialize a fresh local request pack. Never train."""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import re
import shutil
import tempfile
from pathlib import Path
from urllib.parse import unquote, urlsplit

from dsnnml._paths import io_path, plain_path

ROOT = Path(__file__).resolve().parents[1]
SAMPLES = ROOT / "sample_data"
LEGACY_CONTRACTS = {
    "minimal_lstm_blackbox": "timeseries-supervised-v1",
    "minimal_field_chain": "annulus-field-pairs-v1",
    "minimal_field_surrogate": "temporal-field-surrogate-v1",
    "minimal_rbf_reconstruction": "rbf-interpolation-v1",
}


def _json(path):
    return json.loads(io_path(path).read_text(encoding="utf-8"))


def _write(path, value):
    io_path(path.parent).mkdir(parents=True, exist_ok=True)
    with io_path(path).open("x", encoding="utf-8") as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n")


def _local_asset(group, artifact):
    # Historical absolute locations are hints only. Resolve strictly inside this
    # sample group and verify the ORIGINAL digest before any copy or URI rewrite.
    parsed = urlsplit(artifact["uri"])
    if parsed.scheme != "file" or parsed.netloc or parsed.query or parsed.fragment:
        raise ValueError("sample artifact must be a local file URI")
    name = unquote(parsed.path.rsplit("/", 1)[-1])
    if not name or name in {".", ".."} or "/" in name or "\\" in name:
        raise ValueError("invalid sample artifact filename")
    path = group / name
    if io_path(path).resolve(strict=True).parent != io_path(group).resolve(strict=True) or io_path(path).is_symlink():
        raise ValueError("sample artifact redirected outside its group")
    if not io_path(path).is_file() or io_path(path).stat().st_size > 64 * 1024 * 1024:
        raise ValueError("sample artifact is not a bounded regular file")
    digest = "sha256:" + hashlib.sha256(io_path(path).read_bytes()).hexdigest()
    if digest != artifact.get("checksum"):
        raise ValueError("sample checksum differs: " + str(path))
    return path


def load_verification_order(path):
    """Rebase only bundled verifier fixtures. External requests keep their exact URIs."""
    path = plain_path(Path(path).absolute())
    group = path.parent
    sample = (group.parent == SAMPLES and group.name.startswith("minimal_")
              and path.match("production_order*.json"))
    example = (group.parent == ROOT / "examples" / "cnn_nd"
               and group.name in {"conv1d", "conv3d"} and path.name == "production_order.json")
    if not (sample or example):
        return _json(path)
    if plain_path(io_path(path).resolve(strict=True)) != path:
        raise ValueError("bundled verification order redirected")
    order = _json(path)
    for artifact in order["data_bindings"].values():
        artifact["uri"] = _local_asset(group, artifact).as_uri()
    return order


def _contract(group, artifact):
    name = artifact.get("metadata", {}).get("contract_id")
    if name:
        return name
    if group.name == "minimal_reduction_rom":
        return "continuous-lti-v1" if artifact["format"] == "npz" else "field-snapshots-v1"
    return LEGACY_CONTRACTS[group.name]


def _parameters(order, binding, contract):
    if contract == "cifar100-train-subset-v1":
        # Image integrity is independent of training configuration; its file
        # contract rejects all training parameters rather than ignoring them.
        return {}
    nodes = order["recipe_snapshot"]["nodes"]
    node = next(node for node in nodes if node["node_id"] == binding.split(".")[0])
    if contract == "annulus-field-pairs-v1":
        node = next(node for node in nodes if node["component"] == "GNNTopologyModel")
    elif contract == "same-grid-temporal-v1":
        from dsnnml.domain.temporal_graph import DATA_PARAMETERS

        if node["component"] == "JointTemporalField":
            return {key: copy.deepcopy(value) for key, value in node["parameters"].items() if key in DATA_PARAMETERS}
        return copy.deepcopy(order["recipe_snapshot"]["metadata"]["temporal_data"])
    params = copy.deepcopy(node.get("parameters", {}))
    if contract in {"field-snapshots-v1", "continuous-lti-v1"}:
        params["component"] = node["component"]
    return params


def collect(source=SAMPLES):
    """Resolve and verify every shipped order and standalone validation request."""
    from dsnnml.domain.execution import GraphExecutionProfile
    from dsnnml.domain.model_graph import ExecutionPlanner, ModelGraph
    from dsnnml.service.dataset_validation import validate_dataset_artifact
    from dsnnml.service.schemas import ProductionOrderSubmit

    source = plain_path(io_path(source).resolve(strict=True))
    entries = []
    for path in sorted(map(plain_path, io_path(source).glob("minimal_*/production_order*.json"))):
        if plain_path(io_path(path.parent).resolve()).parent != source or io_path(path).is_symlink():
            raise ValueError("sample order redirected")
        order = _json(path)
        checks, assets = [], {}
        for binding, artifact in order["data_bindings"].items():
            asset = _local_asset(path.parent, artifact)
            assets[binding] = asset
            artifact["uri"] = asset.as_uri()
            contract = _contract(path.parent, artifact)
            artifact.setdefault("metadata", {})["contract_id"] = contract
            request = {"contract_id": contract, "artifact": artifact,
                       "parameters": _parameters(order, binding, contract)}
            report = validate_dataset_artifact(**{"contract_id": contract,
                "artifact_value": artifact, "parameters": request["parameters"]}).to_dict()
            if not report["valid"]:
                raise ValueError(f"invalid sample {path.name}/{binding}: {report}")
            checks.append({"binding": binding, "request": request, "report": report})
        ProductionOrderSubmit.model_validate(order)
        graph = ModelGraph.from_dict(order["recipe_snapshot"])
        profile = GraphExecutionProfile.compile(graph, ExecutionPlanner.build(graph))
        if order.get("device") != "cpu":
            raise ValueError("shipped sample must explicitly use CPU")
        entries.append({"path": path, "kind": "production_order", "body": order,
                        "assets": assets, "checks": checks, "execution_shape": profile.shape.value})
    for pattern in ("minimal_*/validation_request.json", "minimal_*/temporal_validation.json"):
        for path in sorted(map(plain_path, io_path(source).glob(pattern))):
            if plain_path(io_path(path.parent).resolve()).parent != source or io_path(path).is_symlink():
                raise ValueError("sample validation request redirected")
            body = _json(path)
            artifact = body["artifact"]
            asset = _local_asset(path.parent, artifact)
            artifact["uri"] = asset.as_uri()
            contract = _contract(path.parent, artifact)
            body["contract_id"] = contract
            report = validate_dataset_artifact(contract, artifact, body["parameters"]).to_dict()
            if not report["valid"]:
                raise ValueError(f"invalid preflight sample {path}: {report}")
            entries.append({"path": path, "kind": "dataset_preflight", "body": body,
                "assets": {"artifact": asset}, "checks": [{"binding": "artifact", "request": body, "report": report}]})
    if not entries:
        raise ValueError("no sample requests found")
    return entries


def _generated_samples(staging):
    from examples.pod_identification_preflight.prepare_request import build_request as identify
    from examples.pod_projection_preflight.prepare_request import build_request as project
    from scripts.generate_cnn_temporal_sample import generate

    project(staging / "minimal_pod_projection", order_filename="production_order.json")
    identify(staging / "minimal_pod_identification", order_filename="production_order.json")
    generate(staging / "minimal_cnn_temporal_2d", height=8, width=8)
    return collect(staging)


def prepare(output_dir, source=SAMPLES):
    """No overwrites. Preserve data bytes; rebase references and scope request keys."""
    root = plain_path(Path(output_dir).absolute())
    if io_path(root).exists():
        raise FileExistsError("choose a new output directory; existing samples are never overwritten")
    entries = collect(source)
    source = plain_path(io_path(source).resolve())
    if source != SAMPLES.resolve():
        catalog_path = source / "sample_catalog.json"
        workflows = _json(catalog_path).get("source_dependent_workflows", []) if io_path(catalog_path).is_file() else []
        if workflows:
            if workflows != _source_workflows():
                raise ValueError("unsupported source workflow catalog")
            for workflow in workflows:
                for key in ("parent_order", "source_validation_request", "definition_validation_request"):
                    path = source / workflow[key]
                    if (io_path(path).is_symlink() or not io_path(path).is_file()
                            or source not in plain_path(io_path(path).resolve()).parents):
                        raise ValueError("missing or redirected source workflow file")
            definition = _json(Path(source) / "cnn-temporal-lstm-definition-request.json")
            expected = {"definition": _json(ROOT / "examples/cnn_temporal_preflight/lstm_component_draft.json")}
            if definition != expected:
                raise ValueError("source workflow definition differs; explicitly rebuild for this version")
        return _materialize(root, entries, include_workflows=bool(workflows))
    with tempfile.TemporaryDirectory(prefix="dsnnml-sample-inputs-") as staging:
        return _materialize(root, entries + _generated_samples(Path(staging)), include_workflows=True)


def _materialize(root, entries, *, include_workflows=False):
    from dsnnml.service.dataset_validation import validate_dataset_artifact

    io_path(root).mkdir(parents=True, exist_ok=False)
    root = plain_path(io_path(root).resolve(strict=True))
    catalog = {"schema_version": "1.0", "synthetic": True, "training_executed": False,
               "validation_scope": "local dataset preflight, production request schema and graph compilation",
               "projection_identity_computed": include_workflows,
               "samples": []}
    for entry in entries:
        group = root / entry["path"].parent.name
        io_path(group).mkdir(exist_ok=True)
        body = copy.deepcopy(entry["body"])
        for binding, asset in entry["assets"].items():
            target = group / asset.name
            if not io_path(target).exists():
                shutil.copyfile(io_path(asset), io_path(target))
            artifact = body["data_bindings"][binding] if entry["kind"] == "production_order" else body["artifact"]
            if "sha256:" + hashlib.sha256(io_path(target).read_bytes()).hexdigest() != artifact["checksum"]:
                raise ValueError("copied sample changed; partial output retained for inspection")
            artifact["uri"] = target.as_uri()
        if entry["kind"] == "production_order":
            # Hash the complete rebased request, not just data: parameter changes
            # must not accidentally reuse a prior sample's idempotency key.
            body.pop("idempotency_key", None)
            digest = hashlib.sha256(json.dumps(body, sort_keys=True, ensure_ascii=False).encode("utf-8")).hexdigest()
            body["idempotency_key"] = "sample-" + digest[:40]
            _write(group / ("graph-validation." + entry["path"].stem + ".json"), {"graph": body["recipe_snapshot"]})
            for node in body["recipe_snapshot"]["nodes"]:
                definition = node.get("parameters", {}).get("component_definition")
                if definition:
                    _write(group / ("component-validation." + entry["path"].stem + "." + node["node_id"] + ".json"),
                           {"definition": definition})
        _write(group / entry["path"].name, body)
        if (include_workflows and entry["kind"] == "dataset_preflight"
                and body["contract_id"] == "cnn-grid-sequence-v1"
                and group.name in {"minimal_cnn_1d", "minimal_cnn_temporal_2d", "minimal_cnn_3d"}):
            # Dataset validation and Run-bound source validation have distinct schemas.
            _write(group / "cnn-source-validation.json",
                   {key: body[key] for key in ("artifact", "parameters")})
        reports = []
        for check in entry["checks"]:
            binding = check["binding"]
            request = copy.deepcopy(check["request"])
            request["artifact"] = body["data_bindings"][binding] if entry["kind"] == "production_order" else body["artifact"]
            name = "dataset-validation." + entry["path"].stem + "." + binding + ".json"
            _write(group / name, request)
            report = validate_dataset_artifact(request["contract_id"], request["artifact"], request["parameters"]).to_dict()
            if not report["valid"]:
                raise ValueError("copied sample failed validation; partial output retained for inspection")
            reports.append({"binding": binding, "request_file": name, "report": report})
        catalog["samples"].append({"file": (group / entry["path"].name).relative_to(root).as_posix(),
            "kind": entry["kind"], "execution_shape": entry.get("execution_shape"),
            "components": [node["component"] for node in body["recipe_snapshot"]["nodes"]]
            if entry["kind"] == "production_order" else [], "validation": reports})
    if include_workflows:
        draft = ROOT / "examples/cnn_temporal_preflight/lstm_component_draft.json"
        _write(root / "cnn-temporal-lstm-definition-request.json", {"definition": _json(draft)})
        catalog["source_dependent_workflows"] = _source_workflows()
    _operation_workflows(root, catalog)
    _write(root / "sample_catalog.json", catalog)
    return catalog


def _operation_workflows(root, catalog):
    """Portable instructions, not executable plans or historical Run authority."""
    import numpy as np

    from dsnnml.domain.artifacts import ArtifactRef
    from dsnnml.service.schemas import IncrementalCandidateSubmit

    def step(method, path):
        return {"method": method, "path": path}

    requests = []
    for sample in catalog["samples"]:
        if sample["file"] not in {"minimal_cnn_field/production_order.local.json",
                                   "minimal_field_surrogate/production_order.local.json"}:
            continue
        order = _json(root / sample["file"])
        node = order["recipe_snapshot"]["nodes"][0]
        source = next(iter(order["data_bindings"].values()))
        source_path = _local_asset((root / sample["file"]).parent, source)
        with io_path(source_path).open("rb") as stream, np.load(stream, allow_pickle=False) as archive:
            arrays = {key: archive[key].copy() for key in archive.files}
        field = node["component"] == "FieldSurrogate"
        for key in arrays:
            if key in {"coarse_fields", "dense_fields"} or key.endswith("targets"):
                arrays[key] += np.asarray(.01, dtype=arrays[key].dtype)
        folder = root / "workflows"
        io_path(folder).mkdir(exist_ok=True)
        stem = "field" if field else "cnn"
        data = folder / (stem + "-candidate.npz")
        with io_path(data).open("xb") as stream:
            np.savez_compressed(stream, **arrays)
        if field:
            axes = {"condition_variables": [f"condition_{i}" for i in range(arrays["conditions"].shape[1])],
                    "field_variables": ["field_0"]}
            contract = "temporal-field-surrogate-v1"
        else:
            axes = {key: node["parameters"][key] for key in ("input_variables", "output_variables")}
            contract = "grid-supervised-v1"
        metadata = {**axes, "contract_id": contract, "synthetic": True,
                    "dataset_version": "synthetic-label-shift-v1"}
        artifact = ArtifactRef.from_local_file(stem + "-candidate", data, kind="dataset", format="npz", metadata=metadata).to_dict()
        retention = copy.deepcopy(source)
        retention["metadata"].update(axes, dataset_version="synthetic-source-v1", contract_id=contract)
        request = {"artifact": artifact, "reason": "仅用于继承权重联调的合成标签偏移样例", "device": "cpu",
                   "epochs": 1, "batch_size": 2,
                   "assessment": {"retention_data": retention, "adaptation_data": artifact}}
        IncrementalCandidateSubmit.model_validate(request)
        relative = "workflows/" + stem + "-candidate-request.json"
        _write(root / relative, request)
        requests.append(relative)
    operations = [
        {"id": "design_component", "steps": [step("GET", "/capabilities/component-designs"),
            step("POST", "/component-definitions/validate"), step("POST", "/model-graphs/validate")]},
        {"id": "fresh", "steps": [step("POST", "/production-orders/validate"), step("POST", "/production-orders")]},
        {"id": "inherit_weights", "steps": [step("GET", "/capabilities/training-modes"),
            step("POST", "/jobs/{job_id}/candidates/validate"), step("POST", "/jobs/{job_id}/candidates")]},
        {"id": "retry", "steps": [step("GET", "/jobs/{job_id}"),
            step("POST", "/jobs/{job_id}/retry/validate"), step("POST", "/jobs/{job_id}/retry")]},
        {"id": "delivery_only", "steps": [step("POST", "/jobs/{job_id}/retry/validate"),
            step("POST", "/jobs/{job_id}/retry"), step("GET", "/jobs/{job_id}/events")]},
        {"id": "maintainer_stop", "steps": [{"operator_only": True,
            "command": "python -m scripts.maintainer_supervisor stop --root <registered-control-root> --checkpoint-stop"},
            {"operator_only": True, "command": "python -m scripts.maintainer_supervisor start --root <registered-control-root>"}]},
    ]
    _write(root / "operation_workflows.json", {"schema_version": "1.0", "execution_authorized": False,
        "requires_live_capabilities_and_preflight": True, "parent_run_ids_included": False,
        "stop_credentials_included": False, "candidate_request_examples": requests, "operations": operations})
    # The data folder is portable on its own; its parent isn't the source root.
    manual = io_path(SAMPLES / "WORKFLOWS.md").read_text(encoding="utf-8")
    manual = re.sub(r"\[([^\]\n]+)\]\(\.\./((?:design|contracts)/[^)]+)\)",
                    r"\1（完整交付包：`release/source/\2`）", manual)
    with io_path(root / "WORKFLOWS.md").open("x", encoding="utf-8", newline="\n") as stream:
        stream.write(manual)
    catalog["operation_workflows"] = "operation_workflows.json"


def _source_workflows():
    return [
            {"component_chain": ["CNNFieldEncoder", "LSTMBlackbox"], "spatial_dimension": dimension,
             "parent_order": parent, "source_validation_request": temporal,
             "definition_validation_request": "cnn-temporal-lstm-definition-request.json",
             "requires_successful_source_run": True, "delivery_format": "onnx"}
            for dimension, parent, temporal in (
                (1, "minimal_cnn_1d/production_order.json", "minimal_cnn_1d/cnn-source-validation.json"),
                (2, "minimal_cnn_field/production_order.local.json", "minimal_cnn_temporal_2d/cnn-source-validation.json"),
                (3, "minimal_cnn_3d/production_order.json", "minimal_cnn_3d/cnn-source-validation.json"),
            )
    ]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--check", action="store_true", help="Read-only source audit; no output or job")
    mode.add_argument("--output-dir", type=Path, help="New directory on the algorithm service host")
    parser.add_argument("--source", type=Path, default=SAMPLES, help="Shipped samples or an unpacked prepared data pack")
    args = parser.parse_args()
    entries = collect(args.source) if args.check else prepare(args.output_dir, source=args.source)["samples"]
    print(json.dumps({"scope": "shipped_files_only" if args.check else "materialized_pack",
                      "production_orders": sum(x["kind"] == "production_order" for x in entries),
                      "preflight_only": sum(x["kind"] == "dataset_preflight" for x in entries),
                      "training_executed": False, "valid": True}, ensure_ascii=False))


if __name__ == "__main__":
    main()
