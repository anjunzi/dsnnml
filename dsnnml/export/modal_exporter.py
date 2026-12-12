"""Atomic coefficient-only ONNX export with actual CPU consistency checks."""
import copy
import hashlib
import json
import os
import uuid

import numpy as np
import onnx
import onnxruntime as ort
import torch

from dsnnml.export.torchscript import torchscript_export
from dsnnml.service.modal_snapshot import validate_modal_snapshot


def export_modal_onnx(path, model, fingerprint, samples, *, check=lambda: None):
    """Does not clear recovery state; caller owns the overall delivery commit."""
    check()
    model = copy.deepcopy(model).cpu().eval()
    config = dict(n_low=model.n_low, n_high=model.n_high, hidden=model.net[0].out_features)
    validate_modal_snapshot(dict(schema_version="1.0", kind="inference_snapshot",
        component="ModalTruncationCompensator", resume_supported=False, config=config,
        training_fingerprint=fingerprint, state_dict=model.state_dict()), model, fingerprint)
    if (not isinstance(samples, torch.Tensor) or samples.device.type != "cpu" or samples.dtype != torch.float32
            or samples.ndim != 2 or not 1 <= len(samples) <= 256 or samples.shape[1] != model.n_low
            or not torch.isfinite(samples).all()):
        raise ValueError("export requires 1..256 finite CPU float32 coefficient samples")
    inputs = samples.detach().clone()
    encoded = json.dumps(fingerprint, sort_keys=True, allow_nan=False, separators=(",", ":")).encode("utf-8")
    identity = hashlib.sha256(encoded).hexdigest()
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
    try:
        torchscript_export(model, (inputs[:1],), str(temporary), input_names=["a_low"], output_names=["a_high"],
            dynamic_axes={"a_low": {0: "batch"}, "a_high": {0: "batch"}}, opset_version=18, dynamo=False)
        graph = onnx.load(str(temporary), load_external_data=False)
        onnx.helper.set_model_props(graph, {"dsnnml.contract": "modal-coefficients-v1",
            "dsnnml.training_fingerprint_sha256": identity,
            "dsnnml.input_mode_range": json.dumps([0, model.n_low]),
            "dsnnml.output_mode_range": json.dumps([model.n_low, model.n_low + model.n_high])})
        onnx.checker.check_model(graph)
        onnx.save(graph, str(temporary))
        options = ort.SessionOptions()
        options.intra_op_num_threads = options.inter_op_num_threads = 1
        session = ort.InferenceSession(temporary.read_bytes(), options, providers=["CPUExecutionProvider"])
        maximum = 0.
        with torch.no_grad():
            for batch in (inputs[:1], inputs):
                check()
                expected = model(batch).numpy()
                actual = session.run(["a_high"], {"a_low": batch.numpy()})[0]
                if (actual.shape != expected.shape or not np.isfinite(actual).all()
                        or not np.isfinite(expected).all() or not np.allclose(actual, expected, rtol=1e-5, atol=1e-6)):
                    raise ValueError("modal ONNX consistency failed")
                maximum = max(maximum, float(np.max(np.abs(actual - expected))))
        digest = hashlib.sha256(temporary.read_bytes()).hexdigest()
        check()
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)
    return dict(model_sha256=digest, training_fingerprint_sha256=identity,
                consistency_samples=len(inputs), max_abs_diff=maximum, full_field_reconstruction=False)
