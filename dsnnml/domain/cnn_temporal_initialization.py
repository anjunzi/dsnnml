"""Internal fresh-order identity; does not grant public execution eligibility."""

import re


def bind_fresh_order(payload, fresh_order_id=None):
    """Return an identity payload; preserve the runtime-policy shape by default."""
    if fresh_order_id is None:
        return dict(payload)
    if (not isinstance(fresh_order_id, str)
            or re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]{0,127}", fresh_order_id) is None):
        raise ValueError("CNN temporal fresh order identity must be a nonempty bounded string")
    return {**payload, "initialization": {"policy": "fresh", "order_id": fresh_order_id}}
