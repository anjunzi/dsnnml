"""Create three tiny files and two no-fit preflight requests, without a server.

Uses explicit scalar arithmetic, not an algorithm model, fitting or simulation
service. A fresh output directory is required; no previous files are replaced.
"""

import argparse
import json
from pathlib import Path

import numpy as np

from dsnnml.domain.artifacts import ArtifactRef


def build_request(destination, *, order_filename="production-order.json"):
    root = Path(destination).resolve()
    root.mkdir(parents=True, exist_ok=False)
    states = [dict(name="x0", unit="K"), dict(name="x1", unit="K")]

    def save(name, arrays, metadata):
        path = root / (name + ".npz")
        np.savez(path, **arrays)
        return ArtifactRef.from_local_file("synthetic-" + name, path, kind="dataset", format="npz",
            version="synthetic-v1", metadata=metadata).to_dict()

    basis = save("basis", dict(basis=np.array([[1.], [0.]]), mean=np.array([3., -2.])),
        dict(contract_id="pod-identification-basis-v1", coordinate_frame="synthetic-grid", states=states,
             fit_group_ids=["synthetic-training-group"]))
    trajectories = []
    for role, initial in (("training", 1.), ("evaluation", 8.)):
        controls = np.array([0., 2., -1.]).reshape(3, 1)
        coefficients, outputs = [initial], []
        for control in controls[:, 0]:
            outputs.append([2 * coefficients[-1] + .4 * control + 7])
            coefficients.append(.8 * coefficients[-1] + .5 * control + .2)
        arrays = dict(states=np.column_stack((np.array(coefficients) + 3, np.full(4, -2.))),
            controls=controls, outputs=np.array(outputs), times_seconds=np.arange(4) * .25)
        trajectories.append(save(role, arrays, dict(contract_id="pod-identification-trajectory-v1",
            coordinate_frame="synthetic-grid", states=states, controls=[dict(name="u", unit="W")],
            outputs=[dict(name="y", unit="K")], group_id="synthetic-" + role + "-group", role=role,
            time_unit="s", control_hold="zero_order", output_alignment="interval_start")))
    request = dict(basis=basis, training=[trajectories[0]], evaluation=[trajectories[1]], sample_period_seconds=.25)
    with (root / "request.json").open("x", encoding="utf-8") as stream:
        json.dump(request, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n")
    recipe_path = Path(__file__).resolve().parents[2] / "contracts/examples/pod-identification-recipe.json"
    recipe = json.loads(recipe_path.read_text(encoding="utf-8"))
    order = dict(name="POD辨识统一预检合成样例", device="cpu", requested_delivery_format="bundle",
        recipe_snapshot=recipe, data_bindings={"identify.basis": basis,
            "identify.training_0": trajectories[0], "identify.evaluation_0": trajectories[1]}, acceptance_criteria=[])
    with (root / order_filename).open("x", encoding="utf-8") as stream:
        json.dump(order, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n")
    return request


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    build_request(args.output)
    print(json.dumps(dict(output=str(args.output.resolve()), request="request.json",
                         production_preflight_request="production-order.json", training_performed=False)))


if __name__ == "__main__":
    main()
