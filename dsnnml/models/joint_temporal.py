"""Frozen POD plus jointly optimized LSTM and residual physical decoder."""

import torch
from torch import nn

from dsnnml.models.temporal_field import TemporalFieldPredictor


class JointTemporalField(TemporalFieldPredictor):
    def __init__(self, *args, decoder_hidden=16, field_scale=None, **kwargs):
        super().__init__(*args, **kwargs)
        self.decoder_hidden = decoder_hidden
        self.residual_decoder = nn.Sequential(
            nn.Linear(self.pod.config.n_modes, decoder_hidden), nn.Tanh(),
            nn.Linear(decoder_hidden, self.field_dim))
        nn.init.zeros_(self.residual_decoder[-1].weight)
        nn.init.zeros_(self.residual_decoder[-1].bias)
        self.register_buffer("field_scale", torch.as_tensor(
            field_scale if field_scale is not None else [1.] * self.field_dim, dtype=torch.float32))

    def forward(self, histories):
        fields = histories.reshape(-1, self.sequence_length, self.field_dim)
        predicted = self.predict_coefficients(self.pod.encode(fields))
        normalized = (predicted - self.network.output_mean) / self.network.output_std
        return self.pod.decode(predicted) + self.residual_decoder(normalized) * self.field_scale
