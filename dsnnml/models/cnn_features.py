"""Isolated frozen CNN features for future staged adapters; no file I/O."""

import copy
import math

import torch
from torch import nn

from dsnnml.domain.cnn_geometry import spatial_dimension
from dsnnml.models.cnn_designed import DesignedCNN, build_cnn_model
from dsnnml.models.cnn_field import CNNFieldEncoder


class FrozenCNNFeatures(nn.Module):
    """Own a CPU float32 backbone copy and pinned input statistics.

    The caller must separately establish snapshot provenance. This library
    module does not load a model, fit normalization or authorize a graph edge.
    Inputs are physical NCL/NCHW/NCDHW flattened rows; output has no physical units.
    It is deliberately not a joint-training adapter: no input/backbone gradient.
    """

    def __init__(self, model, input_mean, input_scale, grid_height=None, grid_width=None, *, grid_shape=None):
        super().__init__()
        if type(model) not in (CNNFieldEncoder, DesignedCNN):
            raise ValueError("features require a built-in or controlled CNN model")
        shape = tuple(grid_shape) if grid_shape is not None else (grid_height, grid_width)
        if any(type(v) is not int or v < 2 for v in shape):
            raise ValueError("feature grid dimensions must be integers >=2")
        config = model.config
        self.in_channels = config.in_channels
        self.spatial_shape = shape
        if len(shape) == 2:
            self.grid_height, self.grid_width = shape
        self.flat_width = self.in_channels * math.prod(shape)
        parameters = {"input_variables": [str(i) for i in range(config.in_channels)],
                      "output_variables": [str(i) for i in range(config.n_outputs)]}
        if type(model) is DesignedCNN:
            parameters["component_definition"] = config.component_definition
        else:
            parameters.update(channels=config.channels, kernel_size=config.kernel_size)
        if len(shape) != spatial_dimension(parameters):
            raise ValueError("feature grid rank differs from CNN spatial dimension")
        # Prove the backbone still matches its declared constructor without
        # allocating real weights or consuming initialization RNG.
        with torch.device("meta"):
            expected = build_cnn_model(parameters)
        if (repr(model.conv) != repr(expected.conv) or repr(model.pool) != repr(expected.pool)
                or [type(m) for m in model.conv.modules()] != [type(m) for m in expected.conv.modules()]
                or type(model.pool) is not type(expected.pool)
                or model.feature_dim != expected.feature_dim):
            raise ValueError("CNN backbone does not match its declared architecture")
        source = model.conv.state_dict()
        expected_state = expected.conv.state_dict()
        if set(source) != set(expected_state):
            raise ValueError("CNN backbone state keys mismatch")
        for key, value in source.items():
            if (value.device.type != "cpu" or value.dtype != expected_state[key].dtype
                    or value.shape != expected_state[key].shape or not torch.isfinite(value).all()):
                raise ValueError("CNN features require finite CPU float32 backbone state")
            if key.endswith(("running_var", "num_batches_tracked")) and not (value >= 0).all():
                raise ValueError("CNN BatchNorm variance/count must be nonnegative")
        for name, value in (("input_mean", input_mean), ("input_scale", input_scale)):
            if (not isinstance(value, torch.Tensor) or value.device.type != "cpu" or value.dtype != torch.float32
                    or tuple(value.shape) != (self.in_channels,) or not torch.isfinite(value).all()
                    or (name == "input_scale" and not (value > 0).all())):
                raise ValueError(name + " must be finite CPU float32 channel statistics with positive scales")
            self.register_buffer(name, value.detach().clone().reshape(1, -1, *([1] * len(shape))))
        self.conv = copy.deepcopy(model.conv)
        self.pool = copy.deepcopy(model.pool)
        self.feature_dim = expected.feature_dim
        self.requires_grad_(False)
        self.train(False)

    def train(self, mode=True):
        # A downstream .train() must not change frozen BN statistics.
        return super().train(False)

    def forward(self, grids):
        if not torch.jit.is_tracing():
            if (grids.device.type != "cpu" or grids.dtype != torch.float32 or grids.ndim != 2
                    or grids.shape[0] < 1 or grids.shape[1] != self.flat_width or not torch.isfinite(grids).all()):
                raise ValueError("features require finite nonempty CPU float32 flattened spatial rows")
        with torch.no_grad():
            grids = grids.reshape(-1, self.in_channels, *self.spatial_shape)
            features = self.pool(self.conv((grids - self.input_mean) / self.input_scale)).flatten(1)
        if not torch.jit.is_tracing() and not torch.isfinite(features).all():
            raise ValueError("CNN features are not finite")
        return features
