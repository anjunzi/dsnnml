"""Create tiny fixed inputs and a real projection identity for HTTP inspection.

Performs a two-state CPU projection to obtain the actual ZIP digest, without
fitting, rollout, registration or retaining that ZIP. Requires a fresh directory.
"""

import argparse
import json
from pathlib import Path

import numpy as np

from dsnnml.domain.artifacts import ArtifactRef
from dsnnml.service.pod_projection_build import build_pod_projection


def build_request(destination, *, order_filename="production-order.json"):
    root = Path(destination).resolve()
    root.mkdir(parents=True, exist_ok=False)
    coordinates = dict(coordinate_frame="synthetic-grid",
        states=[dict(name="x0", unit="K"), dict(name="x1", unit="K")],
        controls=[dict(name="u", unit="W")], outputs=[dict(name="y", unit="K")])

    def save(name, arrays, metadata):
        path = root / (name + ".npz")
        np.savez(path, **arrays)
        return ArtifactRef.from_local_file("synthetic-" + name, path, kind="dataset", format="npz",
            version="synthetic-v1", metadata=metadata).to_dict()

    source = save("source", dict(A=np.diag([-1., -2.]), B=np.array([[1.], [0.]]),
        C=np.array([[2., 0.]]), D=np.zeros((1, 1))), dict(contract_id="pod-continuous-source-v1", **coordinates))
    basis = save("basis", dict(basis=np.array([[1.], [0.]]), mean=np.zeros(2)),
        dict(contract_id="pod-fixed-basis-v1", **{key: coordinates[key] for key in ("coordinate_frame", "states")}))
    raw, built = build_pod_projection(source, basis, sample_period_seconds=.25)
    del raw  # The sample retains no model package and creates no registration.
    times = np.arange(4) * .25
    states = np.column_stack((5 * np.exp(-times), 2 * np.exp(-2 * times)))
    trajectory = save("trajectory", dict(initial_state=states[0], controls=np.zeros((3, 1)),
        times_seconds=times, reference_states=states, reference_outputs=2 * states[:-1, :1]),
        dict(contract_id="pod-projection-trajectory-v1", projection_sha256=built["artifact_sha256"],
             **coordinates, time_unit="s", control_hold="zero_order", output_alignment="interval_start"))
    request = dict(source=source, basis=basis, trajectory=trajectory, sample_period_seconds=.25)
    with (root / "request.json").open("x", encoding="utf-8") as stream:
        json.dump(request, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n")
    recipe_path = Path(__file__).resolve().parents[2] / "contracts/examples/pod-projection-recipe.json"
    recipe = json.loads(recipe_path.read_text(encoding="utf-8"))
    order = dict(name="POD投影统一预检合成样例", device="cpu", requested_delivery_format="bundle",
        recipe_snapshot=recipe, data_bindings={"pod.source": source, "pod.basis": basis,
                                              "pod.trajectory": trajectory}, acceptance_criteria=[])
    with (root / order_filename).open("x", encoding="utf-8") as stream:
        json.dump(order, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n")
    return request


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    build_request(args.output)
    print(json.dumps(dict(output=str(args.output.resolve()), request="request.json", production_preflight_request="production-order.json",
        projection_identity_computed=True, training_performed=False, rollout_performed=False)))


if __name__ == "__main__":
    main()
