#!/usr/bin/env python3
# scripts/phase4_synthetic_integration.py
"""Phase 4 联调演练（合成数据版）：六科目 训练→交付→gRPC→模拟 Runtime 全链。

不等后端真实 Parquet/CFD，用合成数据把**生产链路完整走一遍**，把集成问题提前暴露；
真实数据到位后同一条链只换数据源。链路：

  合成 Parquet（runner 自造）
    → DefaultJobRunner 训练（与 HTTP 服务同一执行路径；HTTP 层已由 service e2e 覆盖）
    → 导出 ONNX step 模型（+distortion 合并轨的辅助 reconstruct）
    → 注册 InferenceEngine + 启动 gRPC server
    → 模拟 Runtime 客户端：CreateSession → Step×N → Reset 复现 → GetStats
    → 一致性：gRPC 输出 vs 直调 onnxruntime（手动 h/c 回灌）逐步对齐

判定口径（联调非精度）：六科目模型全部可注册、逐步推理有限且与直调一致(<1e-4)、
Reset 语义正确、p99 上报正常、无状态 Predict 可用。

用法：.venv/Scripts/python.exe scripts/phase4_synthetic_integration.py
"""

from __future__ import annotations

import logging
import sys
import tempfile
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent.parent))

logging.basicConfig(level=logging.INFO,
                    format="%(asctime)s [%(levelname)s] %(message)s", datefmt="%H:%M:%S")
logger = logging.getLogger("phase4_integration")

_ROOT = Path(__file__).parent.parent
_SHARED = _ROOT / "configs" / "shared_defaults.yaml"
_SUBJECTS = sorted((_ROOT / "configs" / "subjects").glob("*.yaml"))
_OVERRIDES = {"epochs": 2, "seq_len": 16, "stride": 8, "batch_size": 32, "simplify": False}
_N_STEPS = 200


def train_all_subjects(base_dir: Path) -> dict[str, dict]:
    """Phase A：逐科目跑 DefaultJobRunner，收集交付 ONNX。

    主黑匣单轨对缺失数据 fail-fast（生产语义：真实任务不得悄悄用合成数据）；
    联调在此**显式**合成 Parquet 并经白名单 `source_path` override 传入。
    """
    from dsnnml.service.runner import DefaultJobRunner, JobContext
    from dsnnml.training.data import synth_trajectory_parquet

    deliveries: dict[str, dict] = {}
    for cfg_path in _SUBJECTS:
        subject = cfg_path.stem
        job_dir = base_dir / subject
        job_dir.mkdir(parents=True, exist_ok=True)
        synth = synth_trajectory_parquet(
            job_dir / "synthetic" / "run_0001.parquet", rows=8000)
        ctx = JobContext(
            job_id=f"p4_{subject}", config_path=str(cfg_path),
            shared_defaults_path=str(_SHARED), device="cpu", job_dir=job_dir,
            events_path=job_dir / "events.jsonl", card_path=job_dir / "card.json",
            model_path=job_dir / "onnx" / "blackbox_step.onnx",
            overrides={**_OVERRIDES, "source_path": str(synth)},
        )
        summary = DefaultJobRunner()(ctx)
        entry = {"track": summary["track"], "step_onnx": summary.get("onnx_step_model")}
        aux_onnx = job_dir / "auxiliary" / "onnx" / "reconstruct.onnx"
        if aux_onnx.is_file():
            entry["aux_onnx"] = str(aux_onnx)
        deliveries[subject] = entry
        logger.info("Phase A [%s] track=%s step_onnx=%s aux=%s",
                    subject, summary["track"],
                    Path(entry["step_onnx"]).name if entry["step_onnx"] else "-",
                    "yes" if "aux_onnx" in entry else "-")
    return deliveries


def direct_ort_rollout(onnx_path: str, xs: np.ndarray) -> np.ndarray:
    """直调 onnxruntime 手动 h/c 回灌跑同一输入序列（一致性参照）。"""
    import onnxruntime as ort

    sess = ort.InferenceSession(onnx_path, providers=["CPUExecutionProvider"])
    state_in = [i for i in sess.get_inputs() if i.name.startswith(("h_", "c_"))]
    data_in = [i for i in sess.get_inputs() if not i.name.startswith(("h_", "c_"))][0]
    # 生产导出带符号维（'batch'）→ 单步语境取 1（与引擎 _shape 同口径）

    def shp(dims):
        return [d if isinstance(d, int) else 1 for d in dims]

    states = {i.name: np.zeros(shp(i.shape), dtype=np.float32) for i in state_in}
    names = [i.name for i in state_in]
    outs_all = []
    for x in xs:
        outs = sess.run(None, {data_in.name: x.reshape(1, -1), **states})
        for k, name in enumerate(names):
            states[name] = outs[1 + k]
        outs_all.append(outs[0].reshape(-1))
    return np.stack(outs_all)


def simulate_runtime(deliveries: dict[str, dict]) -> list[tuple[str, bool, str]]:
    """Phase B+C：注册模型、起 gRPC、模拟 Runtime 客户端逐科目验证。"""
    import grpc

    from dsnnml.inference import InferenceEngine
    from dsnnml.inference import inference_pb2 as pb
    from dsnnml.inference import inference_pb2_grpc as pb_grpc
    from dsnnml.inference.grpc_server import create_server

    engine = InferenceEngine()
    for subject, d in deliveries.items():
        if d["step_onnx"]:
            engine.register_model(subject, d["step_onnx"])
        if "aux_onnx" in d:
            engine.register_model(f"{subject}_aux", d["aux_onnx"])
    server = create_server(engine, port=0)
    server.start()
    channel = grpc.insecure_channel(f"localhost:{server._port}")
    stub = pb_grpc.InferenceServiceStub(channel)
    logger.info("Phase B gRPC server :%d，已注册 %d 个模型",
                server._port, len(engine.list_models()))

    rng = np.random.default_rng(0)
    results: list[tuple[str, bool, str]] = []
    try:
        for subject, d in deliveries.items():
            if not d["step_onnx"]:
                results.append((subject, False, "无 step 模型"))
                continue
            try:
                s = stub.CreateSession(pb.CreateSessionRequest(model_id=subject))
                xs = rng.standard_normal((_N_STEPS, s.input_dim)).astype(np.float32)
                grpc_outs = []
                for x in xs:
                    r = stub.Step(pb.StepRequest(session_id=s.session_id, inputs=x.tolist()))
                    grpc_outs.append(np.asarray(r.outputs, dtype=np.float32))
                grpc_outs = np.stack(grpc_outs)
                assert np.isfinite(grpc_outs).all(), "输出含 NaN/Inf"
                # 一致性：gRPC vs 直调 ORT
                ref = direct_ort_rollout(d["step_onnx"], xs)
                maxdiff = float(np.abs(grpc_outs - ref).max())
                assert maxdiff < 1e-4, f"gRPC vs 直调不一致 maxdiff={maxdiff:.2e}"
                # Reset 语义：归零后复现首步
                stub.ResetSession(pb.SessionRef(session_id=s.session_id))
                r1 = stub.Step(pb.StepRequest(session_id=s.session_id, inputs=xs[0].tolist()))
                assert np.allclose(r1.outputs, grpc_outs[0], atol=1e-5), "Reset 未复现首步"
                st = stub.GetStats(pb.SessionRef(session_id=s.session_id))
                assert st.count == _N_STEPS + 1 and st.p99_us > 0
                stub.CloseSession(pb.SessionRef(session_id=s.session_id))
                msg = f"{_N_STEPS}步 maxdiff={maxdiff:.1e} p99={st.p99_us:.0f}µs"
                # 辅助无状态模型：Predict 批式
                if "aux_onnx" in d:
                    info = next(m for m in engine.list_models()
                                if m.model_id == f"{subject}_aux")
                    xb = rng.standard_normal((4, info.input_dim)).astype(np.float32)
                    pr = stub.Predict(pb.PredictRequest(
                        model_id=f"{subject}_aux", inputs=xb.reshape(-1).tolist(), batch=4))
                    assert pr.batch == 4 and len(pr.outputs) == 4 * info.output_dim
                    msg += f"  aux_predict=4×{info.output_dim}✓"
                results.append((subject, True, msg))
            except Exception as e:                        # noqa: BLE001
                results.append((subject, False, f"{type(e).__name__}: {e}"))
    finally:
        server.stop(grace=None)
    return results


def main() -> int:
    with tempfile.TemporaryDirectory(prefix="phase4_integ_") as td:
        logger.info("Phase A：六科目合成数据训练 + ONNX 交付（%d 科目）", len(_SUBJECTS))
        deliveries = train_all_subjects(Path(td))
        logger.info("Phase C：模拟 Runtime 客户端逐科目验证（%d 步/科目）", _N_STEPS)
        results = simulate_runtime(deliveries)

    logger.info("─" * 68)
    n_pass = sum(ok for _, ok, _ in results)
    for subject, ok, msg in results:
        logger.info("  %s %-22s %s", "✅" if ok else "❌", subject, msg)
    verdict = n_pass == len(results)
    logger.info("─" * 68)
    logger.info("Phase 4 联调（合成口径）：%d/%d 科目通过 → %s",
                n_pass, len(results), "PASS ✅" if verdict else "FAIL")
    logger.info("─" * 68)
    return 0 if verdict else 1


if __name__ == "__main__":
    raise SystemExit(main())
