# ruff: noqa: E402, I001
"""Inspect the CUDA runtime and optionally execute a real GPU training step."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from dsnnml.service.compute_device import ComputeDeviceError, ComputeDeviceRuntime


def check(device: str, smoke: bool) -> dict:
    runtime = ComputeDeviceRuntime()
    catalog = runtime.catalog()
    try:
        resolved = runtime.resolve(device)
    except ComputeDeviceError as exc:
        raise RuntimeError(
            json.dumps(
                {
                    "code": exc.code,
                    "message": str(exc),
                    "requested": exc.requested,
                    "details": exc.details,
                    "catalog": catalog,
                },
                ensure_ascii=False,
                indent=2,
            )
        ) from exc
    result = {"device": resolved, "catalog": catalog, "smoke_training": None}
    if smoke and resolved.startswith("cuda:"):
        import torch

        torch.manual_seed(17)
        model = torch.nn.Sequential(
            torch.nn.Linear(16, 32),
            torch.nn.ReLU(),
            torch.nn.Linear(32, 4),
        ).to(resolved)
        optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
        features = torch.randn(64, 16, device=resolved)
        targets = torch.randn(64, 4, device=resolved)
        optimizer.zero_grad(set_to_none=True)
        loss = torch.nn.functional.mse_loss(model(features), targets)
        loss.backward()
        optimizer.step()
        torch.cuda.synchronize(resolved)
        result["smoke_training"] = {
            "loss": float(loss.detach().cpu()),
            "allocated_memory_bytes": int(torch.cuda.memory_allocated(resolved)),
            "device_name": torch.cuda.get_device_name(resolved),
        }
    return result


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--no-smoke", action="store_true")
    args = parser.parse_args()
    try:
        result = check(args.device, not args.no_smoke)
    except RuntimeError as exc:
        print(str(exc), file=sys.stderr)
        return 1
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
