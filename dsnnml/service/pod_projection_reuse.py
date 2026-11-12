"""Owned projection stage reuse; never infer optimizer recovery from a bundle."""

import json
from pathlib import Path

from dsnnml.service.pod_projection_contracts import npz_spec
from dsnnml.service.pod_projection_execution import _read, _reference


def verify_inputs(context):
    """Revalidate bounded input bytes before *any* cache lookup, including local."""
    contracts = {"source": "pod-continuous-source-v1", "basis": "pod-fixed-basis-v1",
                 "trajectory": "pod-projection-trajectory-v1"}
    if set(context.inputs) != set(contracts):
        raise ValueError("PODProjection恢复要求三份固定输入。")
    for name, contract in contracts.items():
        if context.cancellation_token is not None:
            context.cancellation_token.raise_if_requested("pod_projection_before_reuse_read")
        ref = _reference(context.inputs[name].to_dict(), "dataset", "npz")
        if ref.metadata.get("contract_id") != contract:
            raise ValueError("PODProjection恢复输入合同不匹配。")
        _read(ref, npz_spec(contract)["byte_limit"])


def supports(context, result):
    descriptor = result.outputs.get("stage_state")
    ref = result.output_artifacts.get("projection")
    if not isinstance(descriptor, dict) or ref is None:
        return False
    return (
        descriptor.get("schema_version") == "1.0"
        and descriptor.get("component") == "PODProjection"
        and descriptor.get("execution_fingerprint") == context.execution_fingerprint
        and ref.kind == "model" and ref.format == "zip"
        and ref.metadata == {"contract_id": "pod-source-projection-v1"}
        and descriptor.get("projection_sha256") == context.inputs["trajectory"].metadata["projection_sha256"]
        and ref.checksum == "sha256:" + descriptor["projection_sha256"]
        and set(result.artifacts) == {"bundle", "card", "report", "provenance"}
        and str(ref.local_path()) == result.artifacts["bundle"]
    )


def rebind_card(artifacts, replacements, run_id, rewrite):
    """Change only the new Run's copied card; preserve original result evidence."""
    path = Path(artifacts["card"])
    card = rewrite(json.loads(path.read_text(encoding="utf-8")), replacements)
    card["job_id"] = card["subject_id"] = run_id
    path.write_text(json.dumps(card, ensure_ascii=False, allow_nan=False, indent=2), encoding="utf-8")
