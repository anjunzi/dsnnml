"""本机最小gRPC模型切换样例；生成合成ONNX，不训练、不部署。

python -m scripts.run_inference_switch_example --output-dir NEW_DIRECTORY
仅监听127.0.0.1随机端口，结束关闭；拒绝覆盖已有目录。
"""

import argparse
import json
import sys
from pathlib import Path


def _model(path, increment):
    """仅演示状态和版本：y=x+h，h_next=h+increment；不是训练好的业务模型。"""
    import onnx
    from onnx import TensorProto, helper

    def tensor(name):
        return helper.make_tensor_value_info(name, TensorProto.FLOAT, [1, 1])
    graph = helper.make_graph([
        helper.make_node("Add", ["x", "h_0"], ["y"]),
        helper.make_node("Add", ["h_0", "increment"], ["h_0_new"]),
    ], "synthetic-version-demo", [tensor("x"), tensor("h_0")],
        [tensor("y"), tensor("h_0_new")],
        [helper.make_tensor("increment", TensorProto.FLOAT, [1], [increment])])
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 13)])
    model.ir_version = 8
    onnx.checker.check_model(model)
    onnx.save(model, str(path))


def _require(condition, message):
    if not condition:
        raise RuntimeError(message)


def run(output):
    import grpc
    from google.protobuf.json_format import MessageToDict

    from dsnnml.inference import InferenceEngine
    from dsnnml.inference import inference_pb2 as pb
    from dsnnml.inference import inference_pb2_grpc as pb_grpc
    from dsnnml.inference.grpc_server import create_server

    root = Path(output).absolute()
    root.mkdir(parents=True, exist_ok=False)
    engine = InferenceEngine()
    versions = {}
    for name, increment in (("demo-v1", 1), ("demo-v2", 10)):
        path = root / (name + ".onnx")
        _model(path, increment)
        versions[name] = engine.register_model(name, str(path))
    trace = []
    server = create_server(engine, port=0, host="127.0.0.1")
    server.start()
    channel = grpc.insecure_channel("127.0.0.1:" + str(server._port))
    try:
        grpc.channel_ready_future(channel).result(timeout=10)
        stub = pb_grpc.InferenceServiceStub(channel)

        def call(method, request, expected_error=None):
            item = {"method": method, "request": MessageToDict(request, preserving_proto_field_name=True)}
            try:
                response = getattr(stub, method)(request, timeout=10)
            except grpc.RpcError as exc:
                item["status"] = exc.code().name
                trace.append(item)
                if expected_error != exc.code():
                    raise
                return None
            _require(expected_error is None, "预期拒绝却成功")
            item.update(status="OK", response=MessageToDict(response, preserving_proto_field_name=True))
            trace.append(item)
            return response

        models = call("ListModels", pb.Empty())
        _require({m.model_id: m.model_sha256 for m in models.models}
                 == {key: value.model_sha256 for key, value in versions.items()}, "目录摘要不匹配")
        session = call("CreateSession", pb.CreateSessionRequest(model_id="demo-v1"))
        ref = pb.SessionRef(session_id=session.session_id)
        _require(call("GetSession", ref) == session, "会话查询不一致")

        def step(info, expected):
            response = call("Step", pb.StepRequest(session_id=info.session_id, inputs=[0],
                expected_revision=info.binding_revision, expected_model_sha256=info.model_sha256))
            _require(list(response.outputs) == [expected], "单步输出不符")
            _require((response.model_id, response.model_sha256, response.binding_revision)
                     == (info.model_id, info.model_sha256, info.binding_revision), "执行身份不符")

        step(session, 0)
        step(session, 1)
        target = versions["demo-v2"]
        changed = call("SwitchSession", pb.SwitchSessionRequest(session_id=session.session_id,
            target_model_id=target.model_id, expected_revision=session.binding_revision,
            expected_model_sha256=session.model_sha256, target_model_sha256=target.model_sha256,
            state_policy="reset"))
        _require(changed.binding_revision == 2 and changed.model_id == target.model_id, "切换身份不符")
        call("Step", pb.StepRequest(session_id=session.session_id, inputs=[0],
            expected_revision=session.binding_revision, expected_model_sha256=session.model_sha256),
            grpc.StatusCode.FAILED_PRECONDITION)
        _require(call("GetStats", ref).count == 0, "旧请求推进了状态/统计")
        step(changed, 0)
        step(changed, 10)
        restored = call("RollbackSession", pb.RollbackSessionRequest(session_id=session.session_id,
            expected_revision=changed.binding_revision, expected_model_sha256=changed.model_sha256,
            state_policy="restore_snapshot"))
        _require(restored.binding_revision == 3 and restored.model_id == session.model_id
                 and not restored.rollback_model_id, "回退身份不符")
        step(restored, 2)  # 恢复切换前状态，非从0重启；外部时钟不在此样例中。
        _require(call("CloseSession", ref).ok, "关闭失败")
        call("GetSession", ref, grpc.StatusCode.NOT_FOUND)
    finally:
        channel.close()
        server.stop(grace=None).wait(timeout=10)
    report = {"contract_id": "inference-switch-example-v1", "synthetic_models": True,
        "training_performed": False, "production_deployment": False,
        "external_time_rollback_verified": False, "exactly_once_verified": False,
        "model_sha256": {key: value.model_sha256 for key, value in versions.items()},
        "expected_outputs": [0, 1, 0, 10, 2], "grpc_trace": trace}
    (root / "verification.json").write_text(
        json.dumps(report, ensure_ascii=False, allow_nan=False, indent=2), encoding="utf-8")
    return root


def main(argv=None):
    """独立入口配置进程策略；嵌入式run不修改宿主配置。"""
    from scripts.grpc_process_policy import configure_standalone_linux_grpc

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", required=True)
    args = parser.parse_args(argv)
    try:
        configure_standalone_linux_grpc()
    except ValueError as exc:
        print(str(exc), file=sys.stderr)
        return 2
    print(run(args.output_dir))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
