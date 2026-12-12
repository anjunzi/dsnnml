"""Create three/five tiny files and two no-fit preflight requests, without a server.

Uses explicit scalar arithmetic, not an algorithm model, fitting or simulation
service. A fresh output directory is required; no previous files are replaced.
"""

import argparse
import json
from pathlib import Path

import numpy as np

from dsnnml.domain.artifacts import ArtifactRef


def build_request(destination, *, order_filename="production-order.json", trajectories_per_role=1):
    if type(trajectories_per_role) is not int or trajectories_per_role not in (1, 2):
        raise ValueError("the bounded sample supports one or two trajectories per role")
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
    roles = [(role, initial + index, index) for role, initial in (("training", 1.), ("evaluation", 8.))
             for index in range(trajectories_per_role)]
    for role, initial, index in roles:
        name = role if index == 0 else role + "-" + str(index)
        controls = np.array([0., 2., -1.]).reshape(3, 1)
        coefficients, outputs = [initial], []
        for control in controls[:, 0]:
            outputs.append([2 * coefficients[-1] + .4 * control + 7])
            coefficients.append(.8 * coefficients[-1] + .5 * control + .2)
        arrays = dict(states=np.column_stack((np.array(coefficients) + 3, np.full(4, -2.))),
            controls=controls, outputs=np.array(outputs), times_seconds=np.arange(4) * .25)
        trajectories.append(save(name, arrays, dict(contract_id="pod-identification-trajectory-v1",
            coordinate_frame="synthetic-grid", states=states, controls=[dict(name="u", unit="W")],
            outputs=[dict(name="y", unit="K")], group_id="synthetic-" + name + "-group", role=role,
            time_unit="s", control_hold="zero_order", output_alignment="interval_start")))
    request = dict(basis=basis, training=trajectories[:trajectories_per_role],
                   evaluation=trajectories[trajectories_per_role:], sample_period_seconds=.25)
    with (root / "request.json").open("x", encoding="utf-8") as stream:
        json.dump(request, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n")
    recipe_path = Path(__file__).resolve().parents[2] / "contracts/examples/pod-identification-recipe.json"
    recipe = json.loads(recipe_path.read_text(encoding="utf-8"))
    bindings = {"identify.basis": basis}
    ports = ["basis"]
    for role in ("training", "evaluation"):
        for index, ref in enumerate(request[role]):
            port = role + "_" + str(index)
            ports.append(port)
            bindings["identify." + port] = ref
    recipe["nodes"][0]["input_ports"] = ports
    order = dict(name="POD辨识统一预检合成样例", device="cpu", requested_delivery_format="bundle",
        recipe_snapshot=recipe, data_bindings=bindings, acceptance_criteria=[])
    with (root / order_filename).open("x", encoding="utf-8") as stream:
        json.dump(order, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n")
    return request


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--trajectories-per-role", type=int, choices=(1, 2), default=1)
    args = parser.parse_args()
    build_request(args.output, trajectories_per_role=args.trajectories_per_role)
    print(json.dumps(dict(output=str(args.output.resolve()), request="request.json",
                         production_preflight_request="production-order.json", training_performed=False)))


if __name__ == "__main__":
    main()
