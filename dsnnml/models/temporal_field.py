"""Same-grid POD/LSTM/decoder composition; fixed observed-history input."""

from __future__ import annotations

from torch import nn

from dsnnml.models.lstm_blackbox import LSTMBlackbox, LSTMBlackboxConfig
from dsnnml.models.reduction import PODReducer


class TemporalFieldPredictor(nn.Module):
    """One stateless call maps a complete physical history to its next field.

    Only the LSTM is trainable. A fixed POD projection is not a joint-training
    implementation. Histories flatten in time/point/variable C order.
    """

    def __init__(self, pod: PODReducer, *, sequence_length: int, hidden_dims,
                 coefficient_mean, coefficient_scale, dropout=0.0):
        super().__init__()
        self.pod = pod
        self.sequence_length = sequence_length
        self.field_dim = pod.config.field_dim
        rank = pod.config.n_modes
        self.network = LSTMBlackbox(LSTMBlackboxConfig(
            input_dim=rank, output_dim=rank, hidden_dims=list(hidden_dims),
            seq_len=sequence_length, dropout=dropout,
            input_mean=coefficient_mean, input_std=coefficient_scale,
            output_mean=coefficient_mean, output_std=coefficient_scale,
        ))

    def predict_coefficients(self, histories):
        return self.network(histories)[:, -1, :]

    def forward(self, histories):
        fields = histories.reshape(-1, self.sequence_length, self.field_dim)
        coefficients = self.pod.encode(fields)
        return self.pod.decode(self.predict_coefficients(coefficients))
