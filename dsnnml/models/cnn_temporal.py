"""Stateless fixed-history CNN -> LSTM, reusing the existing LSTM module."""

import copy
import math

import torch
from torch import nn

from dsnnml.models.cnn_features import FrozenCNNFeatures
from dsnnml.models.lstm_blackbox import LSTMBlackbox, LSTMBlackboxConfig


class FrozenCNNLSTM(nn.Module):
    """Physical flattened history -> next physical target vector.

    Library seam only. Caller binds trusted encoder/data identity and fits
    target statistics using train-window labels only. No source loading here.
    """

    def __init__(self, encoder, sequence_length, target_mean, target_scale, *, hidden_dims=None, dropout=0.):
        super().__init__()
        if type(encoder) is not FrozenCNNFeatures:
            raise ValueError("CNN temporal model requires the controlled frozen encoder")
        if type(sequence_length) is not int or not 1 <= sequence_length <= 1024:
            raise ValueError("sequence_length must be an integer in [1,1024]")
        hidden_dims = [16] if hidden_dims is None else hidden_dims
        if (not isinstance(hidden_dims, list) or not 1 <= len(hidden_dims) <= 4
                or any(type(w) is not int or not 1 <= w <= 512 for w in hidden_dims)):
            raise ValueError("hidden_dims requires 1..4 integer widths in [1,512]")
        if type(dropout) not in (int, float) or not math.isfinite(dropout) or not 0 <= dropout <= 0.8:
            raise ValueError("dropout must be finite and in [0,0.8]")
        for name, value in (("target_mean", target_mean), ("target_scale", target_scale)):
            if (not isinstance(value, torch.Tensor) or value.device.type != "cpu" or value.dtype != torch.float32
                    or value.ndim != 1 or not 1 <= len(value) <= 1024 or not torch.isfinite(value).all()
                    or (name == "target_scale" and not (value > 0).all())):
                raise ValueError(name + " requires finite CPU float32 target statistics with positive scales")
        if target_mean.shape != target_scale.shape:
            raise ValueError("target statistics have different shapes")
        width, count = encoder.feature_dim, 0
        for hidden in hidden_dims:
            count += 4 * hidden * (width + hidden + 2)
            width = hidden
        count += (width + 1) * len(target_mean)
        if count > 5_000_000:
            raise ValueError("CNN temporal LSTM exceeds 5000000 trainable parameters")
        self.encoder = copy.deepcopy(encoder)
        self.sequence_length = sequence_length
        self.input_width = sequence_length * encoder.flat_width
        self.network = LSTMBlackbox(LSTMBlackboxConfig(
            input_dim=encoder.feature_dim, output_dim=len(target_mean), hidden_dims=list(hidden_dims),
            seq_len=sequence_length, dropout=float(dropout),
            output_mean=target_mean.detach().tolist(), output_std=target_scale.detach().tolist()))
        # The existing general LSTM clamps tiny scales; this adapter must retain
        # the caller's explicitly validated, pinned statistics exactly.
        with torch.no_grad():
            self.network.output_std.copy_(target_scale)

    def forward_features(self, features):
        """Internal staged-training seam for trusted frozen feature windows."""
        if not torch.jit.is_tracing():
            if (features.device != self.network.output_mean.device or features.dtype != torch.float32 or features.ndim != 3
                    or features.shape[0] < 1 or tuple(features.shape[1:]) != (self.sequence_length, self.encoder.feature_dim)
                    or not torch.isfinite(features).all()):
                raise ValueError("CNN temporal features require finite (batch,L,F) windows on the LSTM device")
        # Detach even when a caller provides differentiable cached features.
        predictions = self.network(features.detach())[:, -1, :]
        if not torch.jit.is_tracing() and not torch.isfinite(predictions).all():
            raise ValueError("CNN temporal predictions are not finite")
        return predictions

    def forward(self, histories):
        if not torch.jit.is_tracing():
            if (histories.device.type != "cpu" or histories.dtype != torch.float32 or histories.ndim != 2
                    or histories.shape[0] < 1 or histories.shape[1] != self.input_width):
                raise ValueError("CNN temporal input requires CPU float32 flattened (batch,L*C*H*W) histories")
        features = self.encoder(histories.reshape(-1, self.encoder.flat_width))
        return self.forward_features(features.reshape(-1, self.sequence_length, self.encoder.feature_dim))
