"""End-to-end ASGI contracts using the actual operators and registered runtime."""
import json
import tempfile
import time
import unittest

from fastapi.testclient import TestClient

from dsnnml.coupling.runtime import load_runtime
from dsnnml.service.coupling_nextstage_api import create_coupling_app


def constant_boundary_registry():
    return {"schema_version": "1.0", "models": {}, "groups": {"boundary": {
        "variables": [
            {"name": "flux", "unit": "kg/(m^2*s)", "shape": [2]},
            {"name": "h0", "unit": "J/kg", "shape": [2]},
        ],
        "nodes": [{"node_id": "inlet", "operator": "mass_flow_inlet",
                   "configuration": {"mesh_id": "unit-test-mesh", "face_ids": [0, 1],
                                     "areas": [1.0, 1.0], "normals": [[-1.0, 0.0, 0.0]] * 2,
                                     "density": [1.0, 1.0], "target_mass_flow": 6.0,
                                     "target_total_enthalpy": 100.0},
                   "input_bindings": {}, "input_specs": {},
                   "output_bindings": {"f": "flux", "h": "h0"},
                   "output_specs": {"f": {"unit": "kg/(m^2*s)", "shape": [2]},
                                    "h": {"unit": "J/kg", "shape": [2]}},
                   "output_fields": {"f": "mass_flux", "h": "total_enthalpy"}}],
        "solver": {"omega": 1.0},
        "conservation_requirements": [
            {"node_id": "inlet", "metric": "mass", "tolerance": 1.0},
            {"node_id": "inlet", "metric": "energy", "tolerance": 1.0},
        ]}}}


class TestNextStageAPI(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.runtime = load_runtime(constant_boundary_registry(), evidence_dir=self.temp.name)
        self.client = TestClient(create_coupling_app(self.runtime))
        self.client.__enter__()
        self.geometry = {"mesh_id": "m", "face_ids": [0, 1], "areas": [1.0, 1.0]}

    def tearDown(self):
        self.client.__exit__(None, None, None)
        self.temp.cleanup()

    def test_surface_integral_runs_through_http(self):
        payload = dict(self.geometry, areas=[2.0, 3.0], values=[4.0, 10.0], value_unit="Pa")
        response = self.client.post("/coupling/surface-integral", json=payload)
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json()["value"], 38.0)

    def test_zero_net_mass_average_is_explicitly_undefined(self):
        payload = dict(self.geometry, values=[100.0, 200.0], value_unit="J/kg",
                       weighting="signed_mass", mass_flux=[1.0, -1.0])
        response = self.client.post("/coupling/surface-average", json=payload)
        self.assertEqual(response.status_code, 200)
        self.assertIsNone(response.json()["value"])
        self.assertEqual(response.json()["status"], "undefined")

    def test_total_pressure_rule_is_required(self):
        payload = dict(self.geometry, normals=[[1.0, 0.0, 0.0]] * 2,
                       density=[1.0] * 2, velocity=[[3.0, 0.0, 0.0]] * 2,
                       total_enthalpy=[100.0] * 2, total_pressure=[101000.0] * 2)
        response = self.client.post("/coupling/surface-summary", json=payload)
        self.assertEqual(response.status_code, 422)
        self.assertIn("error", response.json())
        payload["total_pressure_rule"] = "area"
        response = self.client.post("/coupling/surface-summary", json=payload)
        self.assertEqual(response.json()["equivalent_total_pressure"], 101000.0)
        self.assertFalse(response.json()["total_pressure_is_conserved"])

    def test_pressure_outlet_cannot_also_prescribe_mass_flow(self):
        payload = dict(self.geometry, mode="pressure_outlet", normals=[[1.0, 0.0, 0.0]] * 2,
                       static_pressure=100000.0)
        response = self.client.post("/coupling/boundary-reconstruct", json=payload)
        self.assertEqual(response.status_code, 200)
        self.assertFalse(response.json()["mass_flow_prescribed"])
        payload["target_mass_flow"] = 2.0
        self.assertEqual(self.client.post("/coupling/boundary-reconstruct", json=payload).status_code, 422)

    def test_strict_values_and_unknown_fields_rejected(self):
        for extra in ({"values": [True, 1.0]}, {"values": ["1", 2.0]}, {"endpoint": "http://example.invalid"}):
            payload = dict(self.geometry, values=[1.0, 2.0], value_unit="Pa")
            payload.update(extra)
            self.assertEqual(self.client.post("/coupling/surface-integral", json=payload).status_code, 422)

    def test_capability_and_unconfigured_runtime(self):
        cap = self.client.get("/coupling/capabilities").json()
        self.assertEqual(len(cap["registered_groups"]), 1)
        self.assertFalse(cap["automatic_rom_replacement"])
        with TestClient(create_coupling_app()) as other:
            response = other.post("/coupling/solver-groups/anything/solve",
                                  json={"initial_state": {}, "idempotency_key": "one"})
            self.assertEqual(response.status_code, 503)
            self.assertEqual(response.json()["error"]["code"], "COUPLING_RUNTIME_NOT_CONFIGURED")

    def test_solve_replay_and_conflict(self):
        payload = {"initial_state": {"flux": [0.0, 0.0], "h0": [10.0, 10.0]}, "idempotency_key": "one"}
        endpoint = "/coupling/solver-groups/boundary/solve"
        first = self.client.post(endpoint, json=payload)
        self.assertEqual(first.status_code, 200)
        result = first.json()
        self.assertEqual(result["status"], "converged")
        self.assertEqual(result["result"]["state"]["flux"], [-3.0, -3.0])
        self.assertTrue(result["result"]["committed"])
        second = self.client.post(endpoint, json=payload).json()
        self.assertTrue(second["idempotent_replay"])
        self.assertEqual(second["run_id"], result["run_id"])
        payload["initial_state"]["flux"] = [-1.0, -1.0]
        self.assertEqual(self.client.post(endpoint, json=payload).status_code, 409)

    def test_async_submit_and_query(self):
        payload = {"initial_state": {"flux": [0.0, 0.0], "h0": [10.0, 10.0]}, "idempotency_key": "async"}
        response = self.client.post("/coupling/solver-groups/boundary/runs", json=payload)
        self.assertEqual(response.status_code, 202)
        deadline = time.monotonic() + 2.0
        while True:
            report = self.client.get("/coupling/solver-groups/boundary/result",
                                     params={"idempotency_key": "async"}).json()
            if report["status"] not in {"pending", "running"} or time.monotonic() > deadline:
                break
            time.sleep(0.001)
        self.assertEqual(report["status"], "converged")

    def test_no_model_url_or_graph_in_public_submission(self):
        payload = {"initial_state": {}, "idempotency_key": "x", "base_url": "http://127.0.0.1"}
        response = self.client.post("/coupling/solver-groups/boundary/runs", json=payload)
        self.assertEqual(response.status_code, 422)

    def test_result_query_rejects_blank_idempotency_key(self):
        response = self.client.get("/coupling/solver-groups/boundary/result",
                                   params={"idempotency_key": " "})
        self.assertEqual(response.status_code, 422)

    def test_missing_rom_evidence_never_passes(self):
        limits = {"field_relative_l2": 0.01, "interface_relative_l2": 0.01,
                  "qoi_relative_l2": 0.01, "mass_residual": 0.001,
                  "energy_residual": 0.001, "minimum_end_to_end_speedup": 2.0}
        response = self.client.post("/coupling/rom-assessments", json={"evidence": {}, "thresholds": limits})
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json()["status"], "not_evaluated")
        self.assertFalse(response.json()["automatic_replacement"])

    def test_openapi_contract_is_serializable_and_contains_all_routes(self):
        response = self.client.get("/openapi.json")
        schema = response.json()
        json.dumps(schema, allow_nan=False)
        self.assertIn("/coupling/surface-summary", schema["paths"])
        self.assertIn("/coupling/solver-groups/{group_id}/runs", schema["paths"])
        self.assertIn("/coupling/rom-assessments", schema["paths"])


if __name__ == "__main__":
    unittest.main()
