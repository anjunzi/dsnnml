"""Linux supervision implementation changes invalidate search recovery identity."""
import hashlib
from pathlib import Path

import pytest

from dsnnml.service.tpe_cnn_execution import tpe_search_identity
from dsnnml.service.tpe_order_contract import prepare_tpe_order
from tests.service.test_tpe_supervision import prepared


@pytest.mark.parametrize("name", ["linux_tpe_process.py", "linux_tpe_binding.py", "linux_tpe_reconcile.py", "tpe_finalization_supervision.py"])
def test_original_supervision_implementation_is_bound_to_recovery_identity(tmp_path, monkeypatch, name):
    order, request, root = prepared(tmp_path)
    compiled = prepare_tpe_order(order, root, request.runtime.run_id)
    args = compiled["context"], compiled["spec"], compiled["timeout_seconds"], compiled["max_reserved_epochs"]
    before, inputs = tpe_search_identity(*args)
    source = Path(__file__).resolve().parents[2] / "dsnnml/service" / name
    assert inputs["implementation"][name] == hashlib.sha256(source.read_bytes()).hexdigest()
    original = Path.read_bytes

    def changed(path):
        raw = original(path)
        return raw + b"\n# simulated owned supervision update\n" if path.resolve() == source else raw

    monkeypatch.setattr(Path, "read_bytes", changed)
    after, _ = tpe_search_identity(*args)
    assert after != before
