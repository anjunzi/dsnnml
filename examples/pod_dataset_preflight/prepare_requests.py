"""Generate five synthetic POD file checks in a NEW directory; no model or fit.

The zero projection hash is intentionally only a well-formed declaration, not a
real bundle identity. This example must not be submitted as a production order.
"""

import argparse
import json
from pathlib import Path

import numpy as np

from dsnnml.domain.artifacts import ArtifactRef
from dsnnml.service.pod_dataset_validation import POD_DATASET_CONTRACTS


def build_requests(destination):
    destination = Path(destination).resolve()
    destination.mkdir(parents=True, exist_ok=False)
    requests = {}
    for contract in POD_DATASET_CONTRACTS:
        states = [dict(name="x0", unit="K"), dict(name="x1", unit="K")]
        meta = dict(contract_id=contract, coordinate_frame="synthetic-grid", states=states)
        if contract.endswith("basis-v1"):
            arrays = dict(basis=np.array([[1.], [0.]]), mean=np.zeros(2))
            if contract == "pod-identification-basis-v1":
                meta["fit_group_ids"] = ["synthetic-training-group"]
        else:
            meta.update(controls=[dict(name="u", unit="W")], outputs=[dict(name="y", unit="K")])
            if contract == "pod-continuous-source-v1":
                arrays = dict(A=-np.eye(2), B=np.ones((2, 1)), C=np.ones((1, 2)), D=np.zeros((1, 1)))
            else:
                arrays = dict(controls=np.ones((3, 1)), times_seconds=np.arange(4) * .25)
                meta.update(time_unit="s", control_hold="zero_order", output_alignment="interval_start")
                if contract == "pod-identification-trajectory-v1":
                    arrays.update(states=np.ones((4, 2)), outputs=np.ones((3, 1)))
                    meta.update(group_id="synthetic-training-group", role="training")
                else:
                    arrays.update(initial_state=np.ones(2), reference_states=np.ones((4, 2)),
                                  reference_outputs=np.ones((3, 1)))
                    meta["projection_sha256"] = "0" * 64
        path = destination / (contract + ".npz")
        np.savez(path, **arrays)
        ref = ArtifactRef.from_local_file("synthetic-" + contract, path, kind="dataset", format="npz",
                                          version="synthetic-v1", metadata=meta).to_dict()
        request = dict(contract_id=contract, artifact=ref,
                       parameters={"sample_period_seconds": .25} if contract.endswith("trajectory-v1") else {})
        requests[contract] = request
        variables = dict(states=[v["name"] for v in states], variable_units={v["name"]: v["unit"] for v in states})
        for source, target in (("controls", "inputs"), ("outputs", "outputs")):
            if source in meta:
                variables[target] = [v["name"] for v in meta[source]]
                variables["variable_units"].update({v["name"]: v["unit"] for v in meta[source]})
        record = dict(schema_version="1.0", dataset_id=ref["artifact_id"], version=ref["version"],
            contract_id=contract, status="draft", synthetic=True, variables=variables,
            artifact=dict(artifact_id=ref["artifact_id"], object_uri="s3://example-only/" + path.name,
                          format="npz", size_bytes=path.stat().st_size, checksum=ref["checksum"]),
            shape_metadata=dict(array_shapes={k: list(v.shape) for k, v in arrays.items()}, pod_metadata=meta),
            validation=dict(status="pending", validated_at=None, validator_version=None, report_uri=None),
            created_by="example-generator", created_at="2026-10-28T00:00:00+08:00",
            description="仅合成单文件检查样例；不是生产订单/真实实验，未上传对象存储或证明投影包身份。")
        for suffix, value in (("request", request), ("dataset-version", record)):
            with (destination / (contract + "." + suffix + ".json")).open("x", encoding="utf-8") as stream:
                json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)
                stream.write("\n")
    return requests


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = build_requests(args.output)
    print(json.dumps(dict(output=str(args.output.resolve()), request_count=len(result), training_performed=False)))


if __name__ == "__main__":
    main()
