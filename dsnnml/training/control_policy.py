"""Bounded CPU ONNX learning-rate policy. Loading is not qualification.

Only small static float32 MLP-like graphs are accepted. Raw observation units
are explicit; normalization/action scaling must be inside the hashed graph.
"""

import hashlib
import json
import math
from dataclasses import asdict

import numpy as np

from dsnnml.training.control_checkpoint import _identity
from dsnnml.training.control_observation import ControlObservation
from dsnnml.training.parameter_control import LearningRateControl

FEATURES = ("completed_epoch", "previous_train_mse", "train_mse", "previous_validation_mse",
            "validation_mse", "gradient_l2_before_clip", "learning_rate", "remaining_epochs", "remaining_seconds")


class FixedLearningRatePolicy:
    def __init__(self, raw, identity, *, target_component, target_architecture_sha256, initial_control):
        """Expected scope must come from the trusted recipe, not model metadata.

        Matching scope proves compatibility only, never policy qualification.
        """
        import onnx
        import onnxruntime as ort

        if (type(target_component) is not str or not 0 < len(target_component) <= 128
                or target_component.strip() != target_component):
            raise ValueError("invalid control policy target component")
        if (type(target_architecture_sha256) is not str or len(target_architecture_sha256) != 64
                or any(c not in "0123456789abcdef" for c in target_architecture_sha256)):
            raise ValueError("invalid control policy target architecture digest")
        if (type(initial_control) is not LearningRateControl or initial_control.last_epoch != 0
                or initial_control.stopped):
            raise ValueError("control policy requires initial control plan")
        self._initial = initial_control
        self._target = (target_component, target_architecture_sha256)
        initial_json = json.dumps(asdict(initial_control), sort_keys=True, separators=(",", ":"), allow_nan=False)
        self._identity = _identity(identity)
        if type(raw) is not bytes or not 0 < len(raw) <= 1024 * 1024:
            raise ValueError("control policy exceeds 1MiB")
        if hashlib.sha256(raw).hexdigest() != self._identity["policy_sha256"]:
            raise ValueError("control policy bytes differ from identity")
        model = onnx.load_model_from_string(raw)
        metadata = {p.key: p.value for p in model.metadata_props}
        required = {"purpose": "training_controller", "observation_contract": "dsnnml-lr-observation-v1",
            "action_contract": "absolute-lr-v1", "gradient_measurement": "last-training-batch-preclip-l2",
            "policy_id": self._identity["policy_id"], "policy_version": self._identity["policy_version"],
            "target_component": target_component, "target_architecture_sha256": target_architecture_sha256,
            "initial_control_sha256": hashlib.sha256(initial_json.encode("utf-8")).hexdigest()}
        if len(metadata) != len(model.metadata_props) or metadata != required:
            raise ValueError("control policy metadata differs")
        if (model.functions or model.training_info or len(model.opset_import) != 1
                or model.opset_import[0].domain != "" or not 13 <= model.opset_import[0].version <= 17
                or len(model.graph.node) > 32 or not model.graph.node or model.graph.sparse_initializer):
            raise ValueError("unsupported control policy graph")
        for node in model.graph.node:
            if (node.domain or node.op_type not in {"Gemm", "Relu", "Tanh", "Sigmoid", "Identity", "Add", "Mul"}
                    or any(a.type in (onnx.AttributeProto.GRAPH, onnx.AttributeProto.GRAPHS,
                                      onnx.AttributeProto.TENSOR, onnx.AttributeProto.TENSORS) for a in node.attribute)):
                raise ValueError("unsupported control policy operator")
        total = 0
        for tensor in model.graph.initializer:
            size = math.prod(tensor.dims)
            total += size
            if (tensor.external_data or tensor.data_location != onnx.TensorProto.DEFAULT
                    or tensor.data_type != onnx.TensorProto.FLOAT or size < 1 or total > 65536):
                raise ValueError("unsupported control policy weights")
            if not np.isfinite(onnx.numpy_helper.to_array(tensor)).all():
                raise ValueError("nonfinite control policy weights")
        onnx.checker.check_model(model)
        inferred = onnx.shape_inference.infer_shapes(model, strict_mode=True)
        info = {v.name: v for v in list(inferred.graph.input) + list(inferred.graph.output) + list(inferred.graph.value_info)}
        def shape(value):
            tensor = value.type.tensor_type
            dims = [d.dim_value for d in tensor.shape.dim]
            if (tensor.elem_type != onnx.TensorProto.FLOAT or not 1 <= len(dims) <= 2
                    or any(d < 1 for d in dims) or math.prod(dims) > 4096):
                raise ValueError("control policy requires bounded static float32 tensors")
            return dims
        if (len(model.graph.input) != 1 or len(model.graph.output) != 1
                or shape(model.graph.input[0]) != [1, len(FEATURES)] or shape(model.graph.output[0]) != [1, 1]):
            raise ValueError("control policy input/output shape differs")
        for node in inferred.graph.node:
            for name in node.output:
                if name not in info:
                    raise ValueError("control policy intermediate shape unavailable")
                shape(info[name])
        options = ort.SessionOptions()
        options.intra_op_num_threads = 1
        options.inter_op_num_threads = 1
        self._session = ort.InferenceSession(raw, sess_options=options, providers=["CPUExecutionProvider"])
        self._input = model.graph.input[0].name
        self._output = model.graph.output[0].name

    @property
    def identity(self):
        return dict(self._identity)

    def validate_state(self, state):
        """Reject configuration drift before inference, outside action fallback."""
        if type(state) is not LearningRateControl:
            raise ValueError("control policy requires typed control state")
        expected = asdict(self._initial)
        actual = asdict(state)
        for key in ("current", "last_epoch", "stopped"):
            expected.pop(key)
            actual.pop(key)
        if actual != expected or (state.last_epoch == 0 and state.current != self._initial.current):
            raise ValueError("control policy configuration differs from initial plan")

    def validate_target(self, component, architecture_sha256):
        if (component, architecture_sha256) != self._target:
            raise ValueError("control policy target differs from training recipe")

    def __call__(self, observation):
        if type(observation) is not ControlObservation or observation.contract != "dsnnml-lr-observation-v1":
            raise ValueError("control policy observation contract differs")
        with np.errstate(over="ignore", invalid="ignore"):
            values = np.asarray([[getattr(observation, key) for key in FEATURES]], dtype=np.float32)
        if not np.isfinite(values).all():
            raise ValueError("control policy observation exceeds float32")
        output = self._session.run([self._output], {self._input: values})[0]
        if output.shape != (1, 1) or output.dtype != np.float32:
            raise ValueError("control policy output contract differs")
        return float(output[0, 0])
