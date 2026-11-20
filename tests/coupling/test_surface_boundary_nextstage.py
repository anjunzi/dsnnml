"""Analytic conservation and failure-boundary tests; no high-fidelity claims."""

import ast
import json
import pathlib
import unittest

import numpy as np

from dsnnml.coupling.boundary_operators import (
    reconstruct_mass_flow_inlet,
    reconstruct_pressure_outlet,
    verify_boundary_conservation,
)
from dsnnml.coupling.surface_operators import (
    CouplingOperatorError,
    surface_average,
    surface_integral,
    surface_summary,
)


class SurfaceOperatorsTests(unittest.TestCase):
    def setUp(self):
        self.geometry = {"mesh_id": "duct-mesh-v1", "face_ids": [10, 20], "areas": [1.0, 2.0]}
        self.normals = [[1.0, 0.0, 0.0], [1.0, 0.0, 0.0]]

    def test_actual_area_scalar_integral_is_not_normalized(self):
        result = surface_integral(**self.geometry, values=[4, 7], value_unit="Pa")
        self.assertEqual(result["value"], 18.0)
        self.assertEqual(result["surface_area"], 3.0)
        self.assertEqual(result["value_unit"], "(Pa)*m^2")

    def test_vector_area_integral(self):
        result = surface_integral(**self.geometry, values=[[1, 2, 3], [4, 5, 6]], value_unit="Pa")
        np.testing.assert_allclose(result["value"], [9, 12, 15])

    def test_normal_flux_keeps_sign_and_tangential_components_do_not_contribute(self):
        result = surface_integral(**self.geometry, normals=self.normals,
                                  values=[[4, 100, 10], [-7, 200, 20]],
                                  value_unit="kg/(m^2*s)", mode="normal_flux")
        self.assertEqual(result["value"], -10.0)

    def test_area_and_mass_averages_are_different(self):
        area = surface_average(**self.geometry, values=[4, 7], value_unit="J/kg")
        mass = surface_average(**self.geometry, values=[4, 7], value_unit="J/kg",
                               weighting="signed_mass", mass_flux=[5, 1])
        self.assertAlmostEqual(area["value"], 6.0)
        self.assertAlmostEqual(mass["value"], 34.0 / 7.0)

    def test_vector_average(self):
        result = surface_average(**self.geometry, values=[[1, 4], [4, 10]], value_unit="m/s")
        np.testing.assert_allclose(result["value"], [3, 8])

    def test_mass_average_zero_net_flow_is_undefined_not_zero(self):
        result = surface_average(**self.geometry, values=[4, 7], value_unit="J/kg",
                                 weighting="signed_mass", mass_flux=[2, -1])
        self.assertEqual(result["status"], "undefined")
        self.assertIsNone(result["value"])
        self.assertEqual(result["denominator"], 0.0)
        json.dumps(result, allow_nan=False)

    def test_near_cancellation_uses_relative_scale(self):
        result = surface_average(**self.geometry, values=[4, 7], value_unit="J/kg",
                                 weighting="signed_mass", mass_flux=[2, -1 + 1e-12])
        self.assertIsNone(result["value"])

    def test_small_positive_area_is_not_replaced_by_epsilon(self):
        geometry = dict(self.geometry, areas=[1e-20, 2e-20])
        result = surface_average(**geometry, values=[4, 7], value_unit="K", zero_atol=0.0)
        self.assertAlmostEqual(result["value"], 6.0)

    def test_forward_reverse_weighting_is_explicit(self):
        forward = surface_average(**self.geometry, values=[4, 7], value_unit="K",
                                  weighting="forward_mass", mass_flux=[2, -1])
        reverse = surface_average(**self.geometry, values=[4, 7], value_unit="K",
                                  weighting="reverse_mass", mass_flux=[2, -1])
        self.assertEqual(forward["value"], 4.0)
        self.assertEqual(reverse["value"], 7.0)

    def test_all_inward_signed_mass_mean_is_defined(self):
        result = surface_average(**self.geometry, values=[4, 7], value_unit="K",
                                 weighting="signed_mass", mass_flux=[-5, -1])
        self.assertAlmostEqual(result["value"], 34.0 / 7.0)
        self.assertEqual(result["denominator"], -7.0)

    def test_compensated_sum_preserves_cancelling_scalar_flux(self):
        result = surface_integral(mesh_id="cancellation", face_ids=[1, 2, 3],
                                  areas=[1, 1, 1], values=[1e16, 1.0, -1e16], value_unit="W/m^2")
        self.assertEqual(result["value"], 1.0)

    def test_mesh_identity_captures_face_order(self):
        first = surface_integral(**self.geometry, values=[4, 7], value_unit="Pa")
        second = surface_integral(**dict(self.geometry, face_ids=[20, 10]), values=[4, 7], value_unit="Pa")
        self.assertNotEqual(first["geometry_sha256"], second["geometry_sha256"])

    def test_summary_matches_independent_integrals(self):
        result = surface_summary(**self.geometry, normals=self.normals,
                                 density=[2, 1], velocity=[[3, 0, 0], [4, 0, 0]],
                                 total_enthalpy=[100, 200], static_pressure=[10, 20],
                                 total_pressure=[11, 22], total_pressure_rule="area")
        self.assertEqual(result["mass_flow"], 14.0)
        self.assertEqual(result["total_enthalpy_flow"], 2200.0)
        self.assertAlmostEqual(result["mass_average_total_enthalpy"], 2200.0 / 14.0)
        self.assertAlmostEqual(result["mass_average_static_pressure"], 220.0 / 14.0)
        self.assertAlmostEqual(result["equivalent_total_pressure"], 55.0 / 3.0)
        self.assertFalse(result["total_pressure_is_conserved"])
        self.assertEqual(result["action"], "direct")

    def test_summary_does_not_infer_total_pressure(self):
        result = surface_summary(**self.geometry, normals=self.normals, density=[1, 1],
                                 velocity=[[2, 0, 0], [2, 0, 0]],
                                 total_enthalpy=[100, 100], static_pressure=[1e5, 1e5])
        self.assertIsNone(result["equivalent_total_pressure"])

    def test_summary_requires_total_pressure_rule(self):
        with self.assertRaises(CouplingOperatorError) as caught:
            surface_summary(**self.geometry, normals=self.normals, density=[1, 1],
                            velocity=[[2, 0, 0], [2, 0, 0]], total_enthalpy=[100, 100],
                            total_pressure=[1000, 1000])
        self.assertEqual(caught.exception.field, "total_pressure_rule")

    def test_summary_reports_reverse_flow_without_absolute_value_repair(self):
        result = surface_summary(**self.geometry, normals=self.normals, density=[1, 1],
                                 velocity=[[2, 0, 0], [-1, 0, 0]], total_enthalpy=[100, 200])
        self.assertEqual(result["mass_flow"], 0.0)
        self.assertEqual(result["forward_mass_flow"], 2.0)
        self.assertEqual(result["reverse_mass_flow"], 2.0)
        self.assertEqual(result["total_enthalpy_flow"], -200.0)
        self.assertIsNone(result["mass_average_total_enthalpy"])
        self.assertTrue(result["mixed_flow"])
        self.assertEqual(result["action"], "recompute")

    def test_reverse_rejection_policy_is_enforced(self):
        with self.assertRaises(CouplingOperatorError) as caught:
            surface_summary(**self.geometry, normals=self.normals, density=[1, 1],
                            velocity=[[2, 0, 0], [-1, 0, 0]], total_enthalpy=[100, 200],
                            backflow_policy="reject")
        self.assertEqual(caught.exception.code, "COUPLING_REVERSE_FLOW")

    def test_signed_equivalent_pressure_nonpositive_cannot_advance(self):
        result = surface_summary(**self.geometry, normals=self.normals, density=[1, 1],
                                 velocity=[[2, 0, 0], [-0.5, 0, 0]], total_enthalpy=[100, 100],
                                 total_pressure=[10, 100], total_pressure_rule="signed_mass")
        self.assertEqual(result["equivalent_total_pressure"], -80.0)
        self.assertEqual(result["action"], "recompute")
        self.assertIn("equivalent_total_pressure_nonpositive", result["reasons"])

    def test_invalid_geometry_and_fields(self):
        cases = [
            {"areas": [1, 0]}, {"areas": [1, -1]}, {"areas": [True, 1]},
            {"areas": [1, float("nan")]}, {"face_ids": [10, 10]}, {"face_ids": [True, 20]},
            {"mesh_id": ""}, {"values": [1]}, {"values": [[1], [2, 3]]},
            {"values": ["1", "2"]}, {"value_unit": ""},
        ]
        for update in cases:
            kwargs = dict(self.geometry, values=[1, 2], value_unit="Pa")
            kwargs.update(update)
            with self.subTest(update=update), self.assertRaises(CouplingOperatorError):
                surface_integral(**kwargs)

    def test_area_vector_is_not_mistaken_for_unit_normal(self):
        with self.assertRaises(CouplingOperatorError):
            surface_integral(**self.geometry, normals=[[2, 0, 0], [1, 0, 0]],
                             values=[[1, 0, 0], [1, 0, 0]], value_unit="kg/(m^2*s)", mode="normal_flux")

    def test_overflow_is_a_structured_failure(self):
        with self.assertRaises(CouplingOperatorError) as caught:
            surface_integral(**dict(self.geometry, areas=[1e300, 1e300]),
                             values=[1e300, 1e300], value_unit="Pa")
        self.assertEqual(caught.exception.code, "COUPLING_NUMERICAL_FAILURE")


class BoundaryOperatorsTests(unittest.TestCase):
    def setUp(self):
        self.inlet = {"mesh_id": "duct-mesh-v1", "face_ids": [10, 20], "areas": [1.0, 2.0],
                      "normals": [[1, 0, 0], [1, 0, 0]], "density": [1.0, 2.0],
                      "target_mass_flow": 7.0, "target_total_enthalpy": 300000.0,
                      "flux_shape": [1.0, 3.0], "enthalpy_profile": [100000.0, 200000.0]}

    def test_reconstruction_preserves_mass_and_total_enthalpy_flow(self):
        result = reconstruct_mass_flow_inlet(**self.inlet)
        np.testing.assert_allclose(result["mass_flux"], [-1.0, -3.0])
        area = np.array(self.inlet["areas"])
        flux = np.array(result["mass_flux"])
        h0 = np.array(result["total_enthalpy"])
        self.assertAlmostEqual(float(np.dot(area, flux)), -7.0)
        self.assertAlmostEqual(float(np.dot(area * flux, h0)), -2100000.0)
        self.assertTrue(result["conservation"]["passed"])
        self.assertEqual(result["prescribed_fields"], ["mass_flux", "total_enthalpy"])
        self.assertNotIn("static_pressure", result)
        self.assertFalse(result["equation_of_state_verified"])
        json.dumps(result, allow_nan=False)

    def test_requested_flux_shape_and_enthalpy_differences_survive(self):
        result = reconstruct_mass_flow_inlet(**self.inlet)
        self.assertAlmostEqual(result["mass_flux"][1] / result["mass_flux"][0], 3.0)
        self.assertAlmostEqual(result["total_enthalpy"][1] - result["total_enthalpy"][0], 100000.0)

    def test_uniform_defaults(self):
        kwargs = dict(self.inlet)
        kwargs.pop("flux_shape")
        kwargs.pop("enthalpy_profile")
        result = reconstruct_mass_flow_inlet(**kwargs)
        np.testing.assert_allclose(result["mass_flux"], [-7.0 / 3, -7.0 / 3])
        np.testing.assert_allclose(result["total_enthalpy"], [300000, 300000])

    def test_velocity_respects_normals_and_supplied_density(self):
        result = reconstruct_mass_flow_inlet(**self.inlet)
        np.testing.assert_allclose(result["diagnostic_fields"]["velocity"], [[-1, 0, 0], [-1.5, 0, 0]])
        np.testing.assert_allclose(result["diagnostic_fields"]["static_enthalpy"],
                                   np.array(result["total_enthalpy"]) - [0.5, 1.125])

    def test_tangent_is_preserved_but_not_in_mass_flow(self):
        result = reconstruct_mass_flow_inlet(**dict(self.inlet, tangential_velocity=[[0, 2, 0], [0, 4, 0]]))
        self.assertEqual(result["diagnostic_fields"]["velocity"][0][1], 2.0)
        self.assertTrue(result["conservation"]["passed"])

    def test_not_really_tangential_input_is_rejected(self):
        with self.assertRaises(CouplingOperatorError) as caught:
            reconstruct_mass_flow_inlet(**dict(self.inlet, tangential_velocity=[[1, 0, 0], [0, 0, 0]]))
        self.assertEqual(caught.exception.field, "tangential_velocity")

    def test_kinetic_energy_infeasible_boundary_is_not_clipped(self):
        kwargs = dict(self.inlet, target_total_enthalpy=0.1, enthalpy_profile=[0.1, 0.1])
        with self.assertRaises(CouplingOperatorError) as caught:
            reconstruct_mass_flow_inlet(**kwargs)
        self.assertEqual(caught.exception.code, "COUPLING_BOUNDARY_INFEASIBLE")

    def test_chosen_enthalpy_profile_may_be_infeasible_even_with_positive_bulk_mean(self):
        with self.assertRaises(CouplingOperatorError):
            reconstruct_mass_flow_inlet(**dict(self.inlet, enthalpy_profile=[-1e7, 1e7]))

    def test_invalid_inlet_conditions(self):
        for update in [{"target_mass_flow": 0.0}, {"target_mass_flow": -1.0},
                       {"flux_shape": [0.0, 0.0]}, {"flux_shape": [1.0, -1.0]},
                       {"density": [0.0, 1.0]}, {"rtol": 1.0}, {"mass_atol": -1.0},
                       {"normals": None}, {"target_total_enthalpy": float("inf")}]:
            with self.subTest(update=update), self.assertRaises(CouplingOperatorError):
                reconstruct_mass_flow_inlet(**dict(self.inlet, **update))

    def test_independent_gate_catches_mass_mismatch_even_with_matching_mean(self):
        result = verify_boundary_conservation(areas=[1, 2], mass_flux=[-2, -6],
                                              total_enthalpy=[300000, 300000],
                                              target_mass_flow=-7, target_enthalpy_flow=-2100000)
        self.assertFalse(result["passed"])
        self.assertFalse(result["mass"]["passed"])
        self.assertFalse(result["total_enthalpy_flow"]["passed"])

    def test_independent_gate_catches_energy_mismatch(self):
        result = verify_boundary_conservation(areas=[1, 2], mass_flux=[-1, -3],
                                              total_enthalpy=[100, 100],
                                              target_mass_flow=-7, target_enthalpy_flow=-1400)
        self.assertTrue(result["mass"]["passed"])
        self.assertFalse(result["total_enthalpy_flow"]["passed"])

    def test_zero_targets_and_strict_tolerance_are_json_safe(self):
        exact = verify_boundary_conservation(areas=[1], mass_flux=[0], total_enthalpy=[1],
                                             target_mass_flow=0, target_enthalpy_flow=0,
                                             mass_atol=0, energy_atol=0, rtol=0)
        mismatch = verify_boundary_conservation(areas=[1], mass_flux=[1], total_enthalpy=[1],
                                                target_mass_flow=0, target_enthalpy_flow=0,
                                                mass_atol=0, energy_atol=0, rtol=0)
        self.assertTrue(exact["passed"])
        self.assertFalse(mismatch["passed"])
        self.assertIsNone(mismatch["mass"]["normalized_residual"])
        json.dumps([exact, mismatch], allow_nan=False)

    def test_pressure_outlet_does_not_prescribe_flow(self):
        keys = ("mesh_id", "face_ids", "areas", "normals")
        result = reconstruct_pressure_outlet(**{k: self.inlet[k] for k in keys}, static_pressure=35000)
        self.assertEqual(result["prescribed_fields"], ["static_pressure"])
        self.assertEqual(result["static_pressure"], [35000, 35000])
        self.assertFalse(result["mass_flow_prescribed"])
        self.assertTrue(result["requires_solver_backflow_thermal_condition"])
        self.assertNotIn("mass_flux", result)

    def test_pressure_outlet_accepts_explicit_backflow_enthalpy(self):
        keys = ("mesh_id", "face_ids", "areas", "normals")
        result = reconstruct_pressure_outlet(**{k: self.inlet[k] for k in keys}, static_pressure=[35000, 36000],
                                             backflow_total_enthalpy=300000)
        self.assertFalse(result["requires_solver_backflow_thermal_condition"])
        self.assertEqual(result["backflow_total_enthalpy"], [300000, 300000])

    def test_pressure_outlet_rejects_gauge_or_nonpositive_pressure(self):
        keys = ("mesh_id", "face_ids", "areas", "normals")
        with self.assertRaises(CouplingOperatorError):
            reconstruct_pressure_outlet(**{k: self.inlet[k] for k in keys}, static_pressure=-2000)

    def test_new_sources_parse_with_python38_grammar(self):
        root = pathlib.Path(__file__).resolve().parents[2]
        for filename in ["surface_operators.py", "boundary_operators.py"]:
            path = root / "dsnnml" / "coupling" / filename
            ast.parse(path.read_text(), filename=str(path), feature_version=(3, 8))


if __name__ == "__main__":
    unittest.main()
