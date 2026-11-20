"""Real numerical operators through the solver adapter and strict HTTP schemas."""

import json
import unittest

import numpy as np
from pydantic import ValidationError

from dsnnml.coupling.operator_adapter import OperatorAdapter
from dsnnml.coupling.solver_group import (
    ConservationRequirement,
    Evaluation,
    NodeSpec,
    PortSpec,
    SolverConfig,
    SolverGroup,
    VariableSpec,
)
from dsnnml.coupling.surface_operators import CouplingOperatorError
from dsnnml.service.coupling_nextstage_schemas import (
    MassFlowBoundaryRequest,
    SurfaceIntegralRequest,
    SurfaceSummaryRequest,
)


class _CountingDownstream:
    def __init__(self):
        self.calls = 0

    def capabilities(self):
        return {"state_mode": "stateless"}

    def checkpoint(self):
        return None

    def restore(self, _snapshot):
        return None

    def commit(self, _evaluation_id):
        return None

    def evaluate(self, inputs, *, evaluation_id, timeout_seconds):
        self.calls += 1
        return Evaluation(outputs={"out": inputs["in"]}, converged=True,
                          output_units={"out": "J/kg"})


class OperatorAdapterIntegrationTests(unittest.TestCase):
    def setUp(self):
        self.geometry = {"mesh_id": "adapter-mesh-v1", "face_ids": [1, 2], "areas": [1.0, 2.0]}
        self.normals = [[1.0, 0.0, 0.0], [1.0, 0.0, 0.0]]

    def evaluate(self, adapter, inputs):
        return adapter.evaluate(inputs, evaluation_id="adapter-test:1:node", timeout_seconds=2.0)

    def test_scalar_integral_unit_and_value_mapping(self):
        adapter = OperatorAdapter("surface_integral", dict(self.geometry, value_unit="Pa"),
                                  {"values": PortSpec("Pa", (2,))},
                                  {"force": PortSpec("(Pa)*m^2")}, {"force": "value"})
        result = self.evaluate(adapter, {"values": [4.0, 7.0]})
        self.assertEqual(result.outputs["force"], 18.0)
        self.assertEqual(result.output_units, {"force": "(Pa)*m^2"})
        self.assertTrue(result.converged)
        self.assertEqual(result.provenance["source_kind"], "operator")
        self.assertEqual(result.provenance["evaluation_id"], "adapter-test:1:node")

    def test_vector_integral_mapping(self):
        adapter = OperatorAdapter("surface_integral", dict(self.geometry, value_unit="Pa"),
                                  {"values": PortSpec("Pa", (2, 3))},
                                  {"force": PortSpec("(Pa)*m^2", (3,))}, {"force": "value"})
        result = self.evaluate(adapter, {"values": [[1, 2, 3], [4, 5, 6]]})
        np.testing.assert_allclose(result.outputs["force"], [9, 12, 15])

    def test_normal_flux_mapping_retains_signed_value(self):
        adapter = OperatorAdapter("surface_integral",
                                  dict(self.geometry, value_unit="kg/(m^2*s)",
                                       normals=self.normals, mode="normal_flux"),
                                  {"values": PortSpec("kg/(m^2*s)", (2, 3))},
                                  {"mass": PortSpec("(kg/(m^2*s))*m^2")}, {"mass": "value"})
        result = self.evaluate(adapter, {"values": [[4, 20, 30], [-7, 20, 30]]})
        self.assertEqual(result.outputs["mass"], -10.0)

    def test_area_average_mapping(self):
        adapter = OperatorAdapter("surface_average", dict(self.geometry, value_unit="K"),
                                  {"values": PortSpec("K", (2,))},
                                  {"temperature": PortSpec("K")}, {"temperature": "value"})
        self.assertAlmostEqual(self.evaluate(adapter, {"values": [4, 7]}).outputs["temperature"], 6.0)

    def test_undefined_average_does_not_create_evaluation(self):
        adapter = OperatorAdapter("surface_average",
                                  dict(self.geometry, value_unit="J/kg", weighting="signed_mass",
                                       mass_flux=[2.0, -1.0]),
                                  {"values": PortSpec("J/kg", (2,))},
                                  {"h": PortSpec("J/kg")}, {"h": "value"})
        with self.assertRaisesRegex(ValueError, "diagnostic-only"):
            self.evaluate(adapter, {"values": [100, 200]})

    def test_summary_mapping_uses_real_mass_and_energy_integrals(self):
        adapter = OperatorAdapter("surface_summary", dict(self.geometry, normals=self.normals),
                                  {"density": PortSpec("kg/m^3", (2,)),
                                   "velocity": PortSpec("m/s", (2, 3)),
                                   "total_enthalpy": PortSpec("J/kg", (2,))},
                                  {"mass": PortSpec("kg/s"), "energy": PortSpec("W"),
                                   "h": PortSpec("J/kg")},
                                  {"mass": "mass_flow", "energy": "total_enthalpy_flow",
                                   "h": "mass_average_total_enthalpy"})
        result = self.evaluate(adapter, {"density": [2, 1], "velocity": [[3, 0, 0], [4, 0, 0]],
                                         "total_enthalpy": [100, 200]})
        self.assertEqual(result.outputs["mass"], 14.0)
        self.assertEqual(result.outputs["energy"], 2200.0)
        self.assertAlmostEqual(result.outputs["h"], 2200.0 / 14.0)

    def test_summary_missing_requested_pressure_is_rejected(self):
        adapter = OperatorAdapter("surface_summary", dict(self.geometry, normals=self.normals,
                                                          density=[1, 1], velocity=[[1, 0, 0], [1, 0, 0]],
                                                          total_enthalpy=[100, 100]),
                                  {}, {"p": PortSpec("Pa")}, {"p": "equivalent_total_pressure"})
        with self.assertRaisesRegex(ValueError, "undefined"):
            self.evaluate(adapter, {})

    def test_summary_recompute_cannot_be_bypassed_by_requesting_only_mass(self):
        adapter = OperatorAdapter("surface_summary", dict(self.geometry, normals=self.normals,
                                                          density=[1, 1], velocity=[[2, 0, 0], [-1, 0, 0]],
                                                          total_enthalpy=[100, 200]),
                                  {}, {"mass": PortSpec("kg/s")}, {"mass": "mass_flow"})
        with self.assertRaisesRegex(ValueError, "diagnostic-only"):
            self.evaluate(adapter, {})

    def _inlet_adapter(self):
        return OperatorAdapter("mass_flow_inlet", dict(self.geometry, normals=self.normals,
                                                       target_mass_flow=7.0, target_total_enthalpy=300000.0,
                                                       flux_shape=[1.0, 3.0], enthalpy_profile=[100000, 200000]),
                               {"density": PortSpec("kg/m^3", (2,))},
                               {"flux": PortSpec("kg/(m^2*s)", (2,)),
                                "h": PortSpec("J/kg", (2,)), "u": PortSpec("m/s", (2, 3))},
                               {"flux": "mass_flux", "h": "total_enthalpy", "u": "diagnostic_fields.velocity"})

    def test_boundary_normalized_conservation_metrics_have_correct_keys_and_semantics(self):
        result = self.evaluate(self._inlet_adapter(), {"density": [1.0, 2.0]})
        np.testing.assert_allclose(result.outputs["flux"], [-1.0, -3.0])
        np.testing.assert_allclose(result.outputs["u"], [[-1, 0, 0], [-1.5, 0, 0]])
        residuals = result.diagnostics["conservation_residuals"]
        raw = result.diagnostics["boundary_conservation"]
        self.assertEqual(residuals["mass"], raw["mass"]["normalized_residual"])
        self.assertEqual(residuals["energy"], raw["total_enthalpy_flow"]["normalized_residual"])
        self.assertLessEqual(residuals["mass"], 1.0)
        self.assertLessEqual(residuals["energy"], 1.0)
        json.dumps(result.diagnostics, allow_nan=False)

    def test_boundary_can_complete_a_solver_group_with_normalized_conservation_gates(self):
        adapter = self._inlet_adapter()
        output_specs = adapter.output_specs
        node = NodeSpec("inlet", adapter, {}, {key: key for key in output_specs},
                        adapter.input_specs, output_specs, {"density": [1.0, 2.0]})
        variables = [VariableSpec(key, spec.unit, spec.shape, atol=1e-8, rtol=1e-10)
                     for key, spec in output_specs.items()]
        group = SolverGroup(variables, [node], SolverConfig(omega=1.0, max_iterations=3),
                            [ConservationRequirement("inlet", "mass", 1.0),
                             ConservationRequirement("inlet", "energy", 1.0)])
        result = group.solve({"flux": [0, 0], "h": [0, 0], "u": [[0, 0, 0], [0, 0, 0]]})
        self.assertEqual(result.status, "converged", result.error)
        self.assertTrue(result.committed)
        self.assertTrue(result.history[-1]["conservation_passed"])

    def test_infeasible_boundary_is_rejected_by_adapter(self):
        adapter = OperatorAdapter("mass_flow_inlet", dict(self.geometry, normals=self.normals,
                                                          target_mass_flow=7.0, target_total_enthalpy=0.01),
                                  {"density": PortSpec("kg/m^3", (2,))},
                                  {"flux": PortSpec("kg/(m^2*s)", (2,))}, {"flux": "mass_flux"})
        with self.assertRaises(CouplingOperatorError) as caught:
            self.evaluate(adapter, {"density": [1.0, 2.0]})
        self.assertEqual(caught.exception.code, "COUPLING_BOUNDARY_INFEASIBLE")

    def test_pressure_outlet_mapping(self):
        adapter = OperatorAdapter("pressure_outlet", dict(self.geometry, normals=self.normals,
                                                         backflow_total_enthalpy=300000),
                                  {"static_pressure": PortSpec("Pa")},
                                  {"p": PortSpec("Pa", (2,))}, {"p": "static_pressure"})
        result = self.evaluate(adapter, {"static_pressure": 35000.0})
        self.assertEqual(result.outputs, {"p": [35000.0, 35000.0]})

    def test_first_operator_failure_never_calls_downstream(self):
        failing = OperatorAdapter("surface_average", dict(self.geometry, value_unit="J/kg",
                                                           values=[100, 200], weighting="signed_mass",
                                                           mass_flux=[2.0, -1.0]),
                                  {}, {"h": PortSpec("J/kg")}, {"h": "value"})
        downstream = _CountingDownstream()
        nodes = [NodeSpec("surface", failing, {}, {"h": "a"}, {}, {"h": PortSpec("J/kg")}),
                 NodeSpec("target", downstream, {"in": "a"}, {"out": "b"},
                          {"in": PortSpec("J/kg")}, {"out": PortSpec("J/kg")})]
        group = SolverGroup([VariableSpec("a", "J/kg"), VariableSpec("b", "J/kg")], nodes)
        result = group.solve({"a": 0.0, "b": 0.0})
        self.assertEqual(result.status, "failed")
        self.assertFalse(result.committed)
        self.assertEqual(downstream.calls, 0)
        self.assertIsNone(result.state)

    def test_unit_mismatch_is_not_silently_converted(self):
        with self.assertRaisesRegex(ValueError, "unit"):
            OperatorAdapter("surface_integral", dict(self.geometry, value_unit="Pa"),
                            {"values": PortSpec("kPa", (2,))},
                            {"force": PortSpec("(Pa)*m^2")}, {"force": "value"})

    def test_dimensionally_equivalent_output_unit_still_requires_explicit_expression(self):
        with self.assertRaisesRegex(ValueError, "unit"):
            OperatorAdapter("surface_integral", dict(self.geometry, value_unit="Pa"),
                            {"values": PortSpec("Pa", (2,))},
                            {"force": PortSpec("N")}, {"force": "value"})

    def test_fixed_and_dynamic_overlap_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "overlaps"):
            OperatorAdapter("surface_average", dict(self.geometry, values=[1, 2], value_unit="K"),
                            {"values": PortSpec("K", (2,))},
                            {"temperature": PortSpec("K")}, {"temperature": "value"})

    def test_unregistered_dynamic_field_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "dynamic field"):
            OperatorAdapter("surface_average", dict(self.geometry, value_unit="K"),
                            {"arbitrary": PortSpec("1")},
                            {"temperature": PortSpec("K")}, {"temperature": "value"})

    def test_evaluation_input_set_must_match_registered_ports(self):
        adapter = OperatorAdapter("surface_average", dict(self.geometry, value_unit="K"),
                                  {"values": PortSpec("K", (2,))},
                                  {"temperature": PortSpec("K")}, {"temperature": "value"})
        for inputs in [{}, {"values": [1, 2], "extra": 1}]:
            with self.subTest(inputs=inputs), self.assertRaisesRegex(ValueError, "input fields"):
                self.evaluate(adapter, inputs)


class StrictOperatorSchemaTests(unittest.TestCase):
    def setUp(self):
        self.integral = {"mesh_id": "strict-mesh", "face_ids": [1, "two"], "areas": [1, 2],
                         "values": [2.0, 3.0], "value_unit": "Pa"}

    def test_physical_integer_numbers_are_allowed_as_float_values(self):
        body = SurfaceIntegralRequest.model_validate(self.integral)
        self.assertEqual(body.areas, [1.0, 2.0])
        self.assertEqual(body.face_ids, [1, "two"])

    def test_boolean_string_nan_infinite_values_are_rejected(self):
        cases = [{"areas": [True, 2.0]}, {"values": [2.0, False]},
                 {"values": ["2.0", 3.0]}, {"values": [2.0, float("nan")]},
                 {"values": [2.0, float("inf")]}, {"face_ids": [True, "two"]},
                 {"face_ids": [1.0, "two"]}, {"undeclared": 1}]
        for update in cases:
            with self.subTest(update=update), self.assertRaises(ValidationError):
                SurfaceIntegralRequest.model_validate(dict(self.integral, **update))

    def test_boolean_in_vector_entry_is_rejected(self):
        with self.assertRaises(ValidationError):
            SurfaceIntegralRequest.model_validate(dict(self.integral, values=[[1.0, True], [1.0, 2.0]]))

    def test_density_booleans_are_rejected(self):
        request = {"mesh_id": "m", "face_ids": [1], "areas": [1.0], "normals": [[1, 0, 0]],
                   "density": [True], "velocity": [[1, 0, 0]], "total_enthalpy": [300000.0]}
        with self.assertRaises(ValidationError):
            SurfaceSummaryRequest.model_validate(request)

    def test_boundary_boolean_scalar_is_rejected(self):
        request = {"mesh_id": "m", "face_ids": [1], "areas": [1.0], "normals": [[1, 0, 0]],
                   "density": [1.0], "target_mass_flow": True, "target_total_enthalpy": 300000.0}
        with self.assertRaises(ValidationError):
            MassFlowBoundaryRequest.model_validate(request)


if __name__ == "__main__":
    unittest.main()
