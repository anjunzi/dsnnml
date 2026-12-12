"""Keep each RBF identity rejection fixture tied to the named fault."""

import json
from contextlib import contextmanager
from copy import deepcopy
from types import SimpleNamespace

import onnx  # noqa: F401 -- retain native import order
import pytest

from tests.service import test_s3_rbf as entry


@pytest.mark.parametrize("fault", ["metadata", "version"])
def test_rbf_identity_fault_mutates_only_its_named_field(tmp_path, monkeypatch, fault):
    request = json.loads((entry.ROOT / "sample_data/minimal_rbf_reconstruction/production_order.local.json").read_text("utf-8"))
    # Match approved_rbf's contract preparation before injecting either fault.
    request["data_bindings"]["lifter.interpolation_data"]["metadata"]["contract_id"] = "rbf-interpolation-v1"
    original = deepcopy(request)
    observed = []

    @contextmanager
    def approved(_):
        yield request, None, None

    class Client:
        def __enter__(self):
            return self

        def __exit__(self, *_):
            pass

        def post(self, url, **kwargs):
            if url == "/production-orders/validate":
                observed.append(deepcopy(kwargs["json"]))
                return SimpleNamespace(status_code=200, json=lambda: {"submission_ready": False})
            assert url == "/production-orders"
            return SimpleNamespace(status_code=422)

        def get(self, url):
            assert url in {"/jobs", "/production-orders"}
            return SimpleNamespace(json=lambda: {"jobs": [], "orders": []})

    monkeypatch.setattr(entry, "approved_rbf", approved)
    monkeypatch.setattr(entry, "create_app", lambda **kwargs: None)
    monkeypatch.setattr(entry, "TestClient", lambda _: Client())
    entry.test_unqualified_rbf_inputs_do_not_create_orders(tmp_path, fault)
    assert len(observed) == 1
    changed = observed[0]
    assert set(changed["data_bindings"]) == set(original["data_bindings"])
    binding = "lifter.interpolation_data"
    before, after = original["data_bindings"][binding], changed["data_bindings"][binding]
    assert {key for key in before.keys() | after.keys() if before.get(key) != after.get(key)} == {fault}
    if fault == "metadata":
        assert after["metadata"]["contract_id"] == before["metadata"]["contract_id"]
    changed["data_bindings"] = original["data_bindings"]
    assert changed == original
