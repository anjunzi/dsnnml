"""Bounded read of a service-owned SAC selection file, not parent admission."""

import hashlib
import io
import re
from pathlib import Path

import torch

from dsnnml.training.sac_parent_weights import validate_selected_weights

MAX_BYTES = 32 * 1024 * 1024


def read_selected_weights(path, expected_sha256, agent, context, selected_episode, policy_state):
    """Caller supplies trusted stage digest/identity; no user path or discovery."""
    path = Path(path).absolute()
    if (not isinstance(expected_sha256, str) or not re.fullmatch("[0-9a-f]{64}", expected_sha256)
            or path.resolve() != path or not path.is_file() or not 0 < path.stat().st_size <= MAX_BYTES):
        raise ValueError("invalid SAC selected weights file")
    with path.open("rb") as stream:
        content = stream.read(MAX_BYTES + 1)
    if len(content) > MAX_BYTES or hashlib.sha256(content).hexdigest() != expected_sha256:
        raise ValueError("SAC selected weights file digest/size mismatch")
    payload = torch.load(io.BytesIO(content), map_location="cpu", weights_only=True)
    validate_selected_weights(payload, agent, context, selected_episode, policy_state)
    return payload
