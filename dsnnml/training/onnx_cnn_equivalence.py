"""Bounded sampled initial equivalence, inside the timed import worker only."""

import hashlib
import math
import sys
from importlib.metadata import version
from pathlib import Path

from dsnnml.training.onnx_cnn_mapping import _digest, map_cnn_weights, mapped_state_digest
from dsnnml.training.onnx_import import OnnxImportError, inspect_model_bytes

RTOL = 1e-4
ATOL = 1e-5
MAX_PROBE_ELEMENTS = 256 * 1024
MAX_ACTIVATION_BYTES = 64 * 1024 * 1024
MAX_MACS = 50_000_000


def probe_plan(target, input_shape):
    """Check estimated allocation/work before any forward or ORT session."""
    from dsnnml.domain.cnn_geometry import kernel_shape, spatial_dimension, spatial_shape

    batch = input_shape[0]
    dynamic = isinstance(batch, str)
    if not dynamic and (type(batch) is not int or batch not in (1, 2)):
        raise OnnxImportError("ONNX_PROBE_BUDGET", "首版数值探针仅接受动态批维或固定批量1/2。")
    batches = [1, 1, 1, 2] if dynamic else [batch] * 4
    spatial = spatial_shape(target)
    dimension = spatial_dimension(target)
    volume = math.prod(spatial)
    width = len(target["input_variables"])
    channels, macs = width, 0
    architecture = target["component_definition"]["architecture"]
    for block in architecture["blocks"]:
        macs += volume * width * block["out_channels"] * math.prod(kernel_shape(block["kernel_size"], dimension))
        width = block["out_channels"]
        channels += width
    for out in [*architecture["head"]["hidden_dims"], len(target["output_variables"])]:
        macs += width * out
        width = out
    largest = max(batches)
    if (largest * volume * len(target["input_variables"]) > MAX_PROBE_ELEMENTS
            or largest * len(target["output_variables"]) > MAX_PROBE_ELEMENTS
            or largest * volume * channels * 4 * 4 > MAX_ACTIVATION_BYTES
            or 2 * sum(batches) * macs > MAX_MACS):
        raise OnnxImportError("ONNX_PROBE_BUDGET", "数值探针输入、激活估算或计算量超过受控上限。")
    return {"batches": batches, "spatial_shape": list(spatial), "estimated_macs": 2 * sum(batches) * macs,
            "estimated_activation_bytes": largest * volume * channels * 4 * 4}


def verify_initial_equivalence(raw, target, *, normalization_wrapper=False, flattened_input=False):
    """Re-map exact bytes; explicit internal wrapper probes are not admission."""
    import numpy as np
    import onnxruntime as ort
    import torch

    from dsnnml.models.cnn_designed import build_cnn_model

    mapping, state = map_cnn_weights(raw, target, normalization_wrapper=normalization_wrapper,
                                   flattened_input=flattened_input)
    inspection = inspect_model_bytes(raw)
    target = mapping["target"]
    plan = probe_plan(target, inspection["inputs"][0]["shape"])
    options = ort.SessionOptions()
    options.intra_op_num_threads = options.inter_op_num_threads = 1
    options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
    options.enable_cpu_mem_arena = options.enable_mem_pattern = False
    try:
        session = ort.InferenceSession(raw, sess_options=options, providers=["CPUExecutionProvider"])
        session.disable_fallback()
        if session.get_providers() != ["CPUExecutionProvider"]:
            raise OnnxImportError("ONNX_PROBE_RUNTIME", "探针仅允许CPU执行器。")
        records, peak = [], 0.
        generator = np.random.default_rng(1729)
        with torch.random.fork_rng(devices=[]):
            model = build_cnn_model(target).eval()
            model.load_state_dict(state, strict=True)
            if normalization_wrapper:
                stats = mapping["normalization"]
                broadcast = (1, len(target["input_variables"]), *([1] * len(plan["spatial_shape"])))
                input_mean = torch.tensor(stats["input_mean"], dtype=torch.float32).reshape(broadcast)
                input_scale = torch.tensor(stats["input_scale"], dtype=torch.float32).reshape(broadcast)
                output_mean = torch.tensor(stats["output_mean"], dtype=torch.float32)
                output_scale = torch.tensor(stats["output_scale"], dtype=torch.float32)
            if mapped_state_digest(model.state_dict()) != mapping["mapped_state_sha256"]:
                raise OnnxImportError("ONNX_MAPPING_CHANGED", "数值探针装载的权重与映射身份不一致。")
            for index, batch in enumerate(plan["batches"]):
                shape = (batch, len(target["input_variables"]), *plan["spatial_shape"])
                if index == 0:
                    values = np.zeros(shape, dtype=np.float32)
                elif index == 1:
                    values = np.ones(shape, dtype=np.float32)
                elif index == 2:
                    values = np.linspace(-1., 1., math.prod(shape), dtype=np.float32).reshape(shape)
                else:
                    values = generator.uniform(-1., 1., shape).astype(np.float32)
                with torch.no_grad():
                    inputs = torch.from_numpy(values.copy())
                    if normalization_wrapper:
                        prediction = model((inputs - input_mean) / input_scale) * output_scale + output_mean
                    else:
                        prediction = model(inputs)
                    expected = prediction.detach().cpu().numpy()
                source_values = values.reshape(batch, -1) if flattened_input else values
                actual = session.run([inspection["outputs"][0]["name"]],
                                     {inspection["inputs"][0]["name"]: source_values})[0]
                required_shape = (batch, len(target["output_variables"]))
                if (actual.shape != required_shape or expected.shape != required_shape
                        or actual.dtype != np.float32 or expected.dtype != np.float32
                        or not np.isfinite(actual).all() or not np.isfinite(expected).all()):
                    raise OnnxImportError("ONNX_EQUIVALENCE_OUTPUT_INVALID", "数值探针输出形状、类型或有限值检查失败。")
                delta = np.abs(actual.astype(np.float64) - expected.astype(np.float64))
                tolerance = ATOL + RTOL * np.abs(expected.astype(np.float64))
                scaled = float(np.max(delta / tolerance))
                if scaled > 1.:
                    raise OnnxImportError("ONNX_EQUIVALENCE_MISMATCH", "原ONNX与映射CNN未通过固定联合容差比较。")
                peak = max(peak, scaled)
                records.append({"case": ("zeros", "ones", "signed_ramp", "seeded_uniform")[index],
                    "shape": list(source_values.shape), "input_sha256": hashlib.sha256(source_values.tobytes()).hexdigest(),
                    "onnx_output_sha256": hashlib.sha256(actual.tobytes()).hexdigest(),
                    "mapped_output_sha256": hashlib.sha256(expected.tobytes()).hexdigest(),
                    "max_abs_error": float(np.max(delta)), "max_scaled_error": scaled})
            if mapped_state_digest(model.state_dict()) != mapping["mapped_state_sha256"]:
                raise OnnxImportError("ONNX_MAPPING_CHANGED", "数值探针改变了初始模型状态。")
        del session
    except OnnxImportError:
        raise
    except Exception as exc:
        raise OnnxImportError("ONNX_PROBE_RUNTIME", "隔离CPU数值探针执行失败。") from exc
    evidence = {"contract": "onnx-cnn-initial-equivalence-v1", "source_sha256": mapping["source_sha256"],
        "mapping_sha256": mapping["mapping_sha256"], "mapped_state_sha256": mapping["mapped_state_sha256"],
        "scope": "bounded_synthetic_cpu_probes", "provider": "CPUExecutionProvider", "rtol": RTOL, "atol": ATOL,
        "reference": "mapped_pytorch_output", "seed": 1729, "plan": plan, "cases": records,
        "runtime": {"python": sys.version, **{name: version(name) for name in ("torch", "numpy", "onnxruntime")}},
        "implementation_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}
    if normalization_wrapper:
        evidence.update(contract="onnx-cnn-normalized-initial-equivalence-v1",
                        reference="mapped_pytorch_with_fixed_source_constants")
    if flattened_input:
        evidence.update(contract="onnx-cnn-flat-normalized-initial-equivalence-v1",
                        input_layout=mapping["input_layout"],
                        reference="mapped_pytorch_grid_with_fixed_source_constants")
    report = {**evidence, "equivalence_sha256": _digest(evidence), "initial_equivalence_status": "passed",
        "max_scaled_error": peak, "training_ready": False,
        "description_zh": "固定有界合成输入上的初始数值一致性通过，不证明全部输入域、物理语义或训练可用。",
        "pending_checks": ["isolated_training_probe", "discard_probe_updates", "data_semantics", "training_admission"]}
    return mapping, report
