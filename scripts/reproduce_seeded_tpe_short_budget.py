"""Explicit minimal CPU/HTTP diagnostic with a NEW 120-second order.

Not a performance SLA or default test. Uses the existing synthetic HTTP scenario,
including optimizer-update prohibitions during delivery recovery. Never removes
old evidence or increases an existing order's budget. Failure leaves its files.
"""

import argparse
import json
from pathlib import Path


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--new-workspace", required=True)
    parser.add_argument("--allow-minimal-cpu", action="store_true")
    args = parser.parse_args(argv)
    if not args.allow_minimal_cpu:
        parser.error("explicit --allow-minimal-cpu is required; this diagnostic trains a tiny NEW root")
    workspace = Path(args.new_workspace).absolute()
    if workspace.exists():
        parser.error("workspace must not exist; old evidence will not be reused or removed")

    import pytest

    from tests.service.test_tpe_seed_root_delivery_failure import (
        test_closed_root_delivery_recovers_via_http_without_training,
    )

    workspace.mkdir()  # Parent must already exist; never clean up failed evidence.
    print(json.dumps({"workspace": str(workspace), "initial_timeout_seconds": 120,
                      "scenario": "export-success", "status": "started"}), flush=True)
    with pytest.MonkeyPatch.context() as patch:
        test_closed_root_delivery_recovers_via_http_without_training(
            workspace, patch, "export", "success", timeout_seconds=120)
    print(json.dumps({"initial_timeout_seconds": 120, "status": "passed",
                      "scope": "one synthetic sample, not an SLA"}), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
