"""Tiny deterministic state models; no pytest or training dependency."""

import onnx
from onnx import TensorProto, helper


def register(engine, directory, name, increment, width=1, stateful=True):
    def tensor(key):
        return helper.make_tensor_value_info(key, TensorProto.FLOAT, [1, width])
    nodes = [helper.make_node("Add", ["x", "h_0" if stateful else "increment"], ["y"])]
    if stateful:
        nodes.append(helper.make_node("Add", ["h_0", "increment"], ["h_0_new"]))
    graph = helper.make_graph(nodes, name,
        [tensor(key) for key in (["x", "h_0"] if stateful else ["x"])],
        [tensor(key) for key in (["y", "h_0_new"] if stateful else ["y"])],
        [helper.make_tensor("increment", TensorProto.FLOAT, [width], [increment] * width)])
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 13)])
    model.ir_version = 8
    path = directory / (name + ".onnx")
    onnx.save(model, str(path))
    return engine.register_model(name, str(path))
