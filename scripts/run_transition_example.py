"""本机双轨gRPC接入演示；合成ONNX、无训练、仅临时回环端口。

python -m scripts.run_transition_example --output-dir NEW_DIRECTORY
拒绝覆盖已有目录；输出请求/响应轨迹，不宣称物理稳定或恰好一次。
"""

import argparse
import json
import sys
from pathlib import Path

from scripts.run_inference_switch_example import _model, _require


def run(output):
    import grpc
    from google.protobuf.json_format import MessageToDict

    from dsnnml.inference import InferenceEngine
    from dsnnml.inference import inference_pb2 as pb
    from dsnnml.inference import inference_pb2_grpc as rpc
    from dsnnml.inference.grpc_server import create_server

    root = Path(output).absolute()
    root.mkdir(parents=True, exist_ok=False)
    engine, refs, trace = InferenceEngine(), [], []
    for name, increment in (("high", 1), ("low", 10)):
        path = root / (name + ".onnx")
        _model(path, increment)
        info = engine.register_model(name, str(path))
        refs.append(dict(model_id=name, model_sha256=info.model_sha256,
                         input_names=["x"], input_units=["1"], output_names=["y"], output_units=["1"]))
    server = create_server(engine, port=0, host="127.0.0.1")
    server.start()
    try:
        with grpc.insecure_channel("127.0.0.1:" + str(server._port)) as channel:
            grpc.channel_ready_future(channel).result(timeout=10)
            stub = rpc.InferenceServiceStub(channel)

            def call(method, request, expected_error=None):
                item = dict(method=method, request=MessageToDict(request, preserving_proto_field_name=True))
                trace.append(item)
                try:
                    result = getattr(stub, method)(request, timeout=10)
                except grpc.RpcError as exc:
                    item["status"] = exc.code().name
                    if expected_error != exc.code():
                        raise
                    return None
                _require(expected_error is None, "预期拒绝却成功")
                item.update(status="OK", response=MessageToDict(result, preserving_proto_field_name=True))
                return result

            info = call("CreateTransition", pb.CreateTransitionRequest(high=refs[0], low=refs[1],
                window=dict(t_start=0., t_end=1., smoothness="c1"), initial_state_policy="zero"))
            ref = pb.TransitionRef(transition_id=info.transition_id)
            for index, (time_value, expected) in enumerate(((0., 0.), (.5, 5.5), (1., 20.), (2., 30.))):
                request = pb.TransitionStepRequest(transition_id=info.transition_id, inputs=[0.],
                                                   time_value=time_value, expected_step=index)
                result = call("StepTransition", request)
                _require(list(result.outputs) == [expected], "混合输出不符")
                _require(result.high.model_sha256 == refs[0]["model_sha256"]
                         and result.low.model_sha256 == refs[1]["model_sha256"], "模型身份不符")
                _require(call("StepTransition", request) == result, "最近成功响应重放不一致")
                changed = pb.TransitionStepRequest()
                changed.CopyFrom(request)
                changed.inputs[0] = 1.
                call("StepTransition", changed, grpc.StatusCode.FAILED_PRECONDITION)
                current = call("GetTransition", ref)
                _require(current.next_step == index + 1 and current.last_time == time_value,
                         "查询步号/时间不符")
            _require(call("CloseTransition", ref).ok, "关闭失败")
            call("GetTransition", ref, grpc.StatusCode.NOT_FOUND)
    finally:
        _require(server.stop(0).wait(10), "服务关闭回收超时")
    _require(not engine._sessions, "双轨状态未回收")
    report = dict(contract_id="transition-grpc-example-v1", synthetic_models=True,
                  training_performed=False, production_deployment=False,
                  physical_stability_verified=False, lost_response_recovery_verified=False,
                  latest_response_replay_verified=True,
                  expected_outputs=[0., 5.5, 20., 30.], grpc_trace=trace)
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
