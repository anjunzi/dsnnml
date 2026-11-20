"""Numerical/transaction tests for the dependency-light next-stage core.

Load this file directly so these CPU tests do not import the legacy coupling
package's optional PyTorch operators.  No remote solver or training is launched.
"""

import importlib.util
import json
import pathlib
import sys
import time
import unittest

import numpy as np


MODULE_PATH = pathlib.Path(__file__).resolve().parents[2] / "dsnnml" / "coupling" / "solver_group.py"
SPEC = importlib.util.spec_from_file_location("solver_group_nextstage_test_target", MODULE_PATH)
sg = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = sg
SPEC.loader.exec_module(sg)


class MemoryAdapter:
    def __init__(self, operation, *, state=7, units=None, diagnostics=None,
                 state_mode="checkpoint_restore", converged=True):
        self.operation = operation
        self.state = state
        self.units = units or {"out": "1"}
        self.diagnostics = diagnostics or {}
        self.state_mode = state_mode
        self.converged = converged
        self.seen_states = []
        self.seen_inputs = []
        self.restore_calls = 0
        self.commit_calls = []
        self.fail_restore = False
        self.fail_commit = False
        self.provenance = {"evidence_kind": "synthetic_test", "model_version": "1"}
        self.deadline = None

    def set_deadline(self, deadline):
        self.deadline = deadline

    def capabilities(self):
        return {"state_mode": self.state_mode}

    def checkpoint(self):
        return {"state": self.state}

    def restore(self, snapshot):
        self.restore_calls += 1
        if self.fail_restore:
            raise RuntimeError("recovery is unproven")
        self.state = snapshot["state"]

    def evaluate(self, inputs, *, evaluation_id, timeout_seconds):
        if timeout_seconds <= 0:
            raise AssertionError("adapter received no execution budget")
        self.seen_states.append(self.state)
        self.seen_inputs.append(inputs)
        if self.state_mode == "checkpoint_restore":
            self.state += 1
        outputs = self.operation(inputs)
        return sg.Evaluation(outputs, self.converged, dict(self.units),
                             dict(self.diagnostics), dict(self.provenance))

    def commit(self, evaluation_id):
        if self.fail_commit:
            raise RuntimeError("commit refused")
        self.commit_calls.append(evaluation_id)


def scalar_group(adapter, *, config=None, conservation=()):
    return sg.SolverGroup(
        [sg.VariableSpec("x", "1", atol=1e-9, rtol=0.0)],
        [sg.NodeSpec("model", adapter, {"input": "x"}, {"out": "x"},
                     {"input": sg.PortSpec("1")}, {"out": sg.PortSpec("1")})],
        config=config or sg.SolverConfig(omega=1.0),
        conservation_requirements=conservation,
    )


class TestSteadySolverGroup(unittest.TestCase):
    def test_affine_contraction_known_solution_and_no_state_drift(self):
        model = MemoryAdapter(lambda inputs: {"out": 0.5 * inputs["input"] + 1})
        result = scalar_group(model).solve({"x": 0.0}, run_id="affine")
        self.assertEqual(result.status, "converged")
        self.assertAlmostEqual(result.state["x"], 2.0, places=8)
        self.assertTrue(result.committed)
        self.assertFalse(result.restored)
        self.assertEqual(model.state, 8)
        self.assertGreater(len(model.seen_states), 1)
        self.assertEqual(set(model.seen_states), {7})
        self.assertEqual(len(model.commit_calls), 1)
        self.assertIsNone(model.deadline)
        self.assertLessEqual(result.history[-1]["max_scaled_residual"], 1)
        self.assertEqual(result.costs["model"]["evaluation_count"], result.iterations)
        self.assertTrue(all(e["evaluation_id"].startswith("affine:") for e in result.evaluations))
        self.assertEqual(len({e["evaluation_id"] for e in result.evaluations}), result.iterations)
        json.dumps(result.to_dict(), allow_nan=False)

    def test_two_nodes_use_gauss_seidel_updated_inputs_and_fixed_inputs(self):
        first = MemoryAdapter(lambda inputs: {"out": 0.5 * inputs["b"] + inputs["offset"]})
        second = MemoryAdapter(lambda inputs: {"out": 0.25 * inputs["a"] + 1})
        nodes = [
            sg.NodeSpec("first", first, {"b": "y"}, {"out": "x"},
                        {"b": sg.PortSpec("1"), "offset": sg.PortSpec("1")},
                        {"out": sg.PortSpec("1")}, {"offset": 1.0}),
            sg.NodeSpec("second", second, {"a": "x"}, {"out": "y"},
                        {"a": sg.PortSpec("1")}, {"out": sg.PortSpec("1")}),
        ]
        group = sg.SolverGroup([sg.VariableSpec("x", "1", rtol=0),
                                sg.VariableSpec("y", "1", rtol=0)], nodes,
                               sg.SolverConfig(omega=1))
        result = group.solve({"x": 0, "y": 0})
        self.assertEqual(result.status, "converged")
        self.assertEqual(second.seen_inputs[0]["a"], 1)
        self.assertAlmostEqual(result.state["x"], 12 / 7, places=7)
        self.assertAlmostEqual(result.state["y"], 10 / 7, places=7)

    def test_oscillation_is_stabilized_by_relaxation(self):
        model = MemoryAdapter(lambda inputs: {"out": 2 - inputs["input"]})
        result = scalar_group(model, config=sg.SolverConfig(omega=0.5)).solve({"x": 0})
        self.assertEqual(result.status, "converged")
        self.assertEqual(result.state["x"], 1)
        self.assertEqual(result.iterations, 2)

    def test_small_relaxation_never_fakes_convergence(self):
        model = MemoryAdapter(lambda inputs: {"out": inputs["input"] + 1})
        config = sg.SolverConfig(omega=1e-14, omega_min=1e-14, max_iterations=3)
        result = scalar_group(model, config=config).solve({"x": 0})
        self.assertEqual(result.status, "not_converged")
        self.assertIsNone(result.state)
        self.assertFalse(result.committed)
        self.assertTrue(result.restored)
        self.assertEqual(model.state, 7)
        self.assertGreater(result.history[-1]["max_scaled_residual"], 1e8)

    def test_aitken_is_bounded_and_reaches_known_solution(self):
        model = MemoryAdapter(lambda inputs: {"out": 2 - 2 * inputs["input"]})
        cfg = sg.SolverConfig(method="aitken", omega=0.5, omega_min=0.1, omega_max=1)
        result = scalar_group(model, config=cfg).solve({"x": 0})
        self.assertEqual(result.status, "converged")
        self.assertAlmostEqual(result.state["x"], 2 / 3, places=8)
        self.assertLess(result.iterations, 10)
        self.assertTrue(all(0.1 <= item["relaxation"] <= 1 for item in result.history))

    def test_aitken_degenerate_difference_is_finite(self):
        model = MemoryAdapter(lambda inputs: {"out": inputs["input"] + 1})
        result = scalar_group(model, config=sg.SolverConfig(method="aitken", max_iterations=4)).solve({"x": 0})
        self.assertEqual(result.status, "not_converged")
        self.assertTrue(any(item.get("aitken_fallback") for item in result.history))
        json.dumps(result.to_dict(), allow_nan=False)

    def test_conservation_required_even_if_fixed_point_is_exact(self):
        model = MemoryAdapter(lambda inputs: {"out": inputs["input"]},
                              diagnostics={"conservation_residuals": {"mass": 0.2}})
        requirement = sg.ConservationRequirement("model", "mass", 1e-3)
        result = scalar_group(model, config=sg.SolverConfig(max_iterations=2),
                              conservation=[requirement]).solve({"x": 1})
        self.assertEqual(result.status, "not_converged")
        self.assertEqual(result.reason, "conservation_not_satisfied")
        self.assertIsNone(result.state)
        self.assertFalse(result.committed)
        self.assertEqual(model.commit_calls, [])

    def test_missing_or_invalid_conservation_evidence_is_rejected(self):
        for diagnostic in ({}, {"conservation_residuals": {"mass": -1}},
                           {"conservation_residuals": {"mass": float("nan")}}):
            with self.subTest(diagnostic=diagnostic):
                model = MemoryAdapter(lambda inputs: {"out": 1}, diagnostics=diagnostic)
                result = scalar_group(model, conservation=[sg.ConservationRequirement("model", "mass", 0.01)]).solve({"x": 1})
                self.assertEqual(result.status, "failed")
                self.assertEqual(model.state, 7)
                json.dumps(result.to_dict(), allow_nan=False)

    def test_valid_conservation_and_internal_convergence_are_both_required(self):
        model = MemoryAdapter(lambda inputs: {"out": 1}, converged=False,
                              diagnostics={"conservation_residuals": {"mass": 0}})
        result = scalar_group(model, conservation=[sg.ConservationRequirement("model", "mass", 1e-3)]).solve({"x": 1})
        self.assertEqual(result.reason, "model_not_converged")
        self.assertTrue(result.restored)

    def test_recompute_stops_before_next_model(self):
        first = MemoryAdapter(lambda inputs: {"out": 1}, diagnostics={"action": "recompute"})
        second = MemoryAdapter(lambda inputs: {"out": 1})
        group = self._two_independent(first, second)
        result = group.solve({"x": 0, "y": 0})
        self.assertEqual(result.reason, "model_requires_recompute")
        self.assertEqual(second.seen_states, [])
        self.assertEqual(first.state, 7)

    def _two_independent(self, first, second, config=None):
        return sg.SolverGroup(
            [sg.VariableSpec("x", "1"), sg.VariableSpec("y", "1")],
            [sg.NodeSpec("a", first, {"input": "x"}, {"out": "x"},
                         {"input": sg.PortSpec("1")}, {"out": sg.PortSpec("1")}),
             sg.NodeSpec("b", second, {"input": "y"}, {"out": "y"},
                         {"input": sg.PortSpec("1")}, {"out": sg.PortSpec("1")})],
            config=config or sg.SolverConfig(omega=1),
        )

    def test_second_model_failure_restores_entire_group(self):
        def fail(_inputs):
            raise RuntimeError("solver failed after changing its state")
        first = MemoryAdapter(lambda inputs: {"out": 1})
        second = MemoryAdapter(fail)
        result = self._two_independent(first, second).solve({"x": 0, "y": 0})
        self.assertEqual(result.status, "failed")
        self.assertTrue(result.restored)
        self.assertEqual((first.state, second.state), (7, 7))
        self.assertEqual(result.costs["b"]["failed_evaluation_count"], 1)
        self.assertEqual(len(result.evaluations), 2)
        self.assertIsNone(result.state)

    def test_failed_restore_stops_with_unknown_state_and_no_retry(self):
        model = MemoryAdapter(lambda inputs: {"out": inputs["input"] + 1})
        model.fail_restore = True
        result = scalar_group(model).solve({"x": 0})
        self.assertEqual(result.status, "state_unknown")
        self.assertFalse(result.restored)
        self.assertFalse(result.to_dict()["state_known"])
        self.assertEqual(model.restore_calls, 1)
        self.assertEqual(len(model.seen_states), 1)
        self.assertIn("model", result.rollback_errors)

    def test_commit_failure_restores_models_already_committed(self):
        first = MemoryAdapter(lambda inputs: {"out": 1})
        second = MemoryAdapter(lambda inputs: {"out": 1})
        second.fail_commit = True
        result = self._two_independent(first, second).solve({"x": 1, "y": 1})
        self.assertEqual(result.status, "failed")
        self.assertTrue(result.restored)
        self.assertEqual((first.state, second.state), (7, 7))
        self.assertEqual(len(first.commit_calls), 1)
        self.assertFalse(result.committed)

    def test_evaluation_budget_restores_partial_iteration(self):
        first = MemoryAdapter(lambda inputs: {"out": 1})
        second = MemoryAdapter(lambda inputs: {"out": 1})
        result = self._two_independent(first, second, sg.SolverConfig(max_evaluations=1)).solve({"x": 0, "y": 0})
        self.assertEqual(result.reason, "evaluation_budget_exhausted")
        self.assertEqual(result.status, "not_converged")
        self.assertEqual(len(result.evaluations), 1)
        self.assertEqual((first.state, second.state), (7, 7))

    def test_model_timeout_is_not_accepted_as_success(self):
        def slow(_inputs):
            time.sleep(0.01)
            return {"out": 1}
        model = MemoryAdapter(slow)
        result = scalar_group(model, config=sg.SolverConfig(model_timeout_seconds=0.001)).solve({"x": 1})
        self.assertEqual(result.reason, "model_timeout")
        self.assertEqual(result.status, "failed")
        self.assertEqual(model.state, 7)
        self.assertEqual(result.costs["model"]["failed_evaluation_count"], 1)

    def test_stateless_timeout_without_quiescence_is_state_unknown(self):
        model = MemoryAdapter(lambda inputs: {"out": 1}, state_mode="stateless")
        model.state_unknown = False
        def uncertain(_inputs, *, evaluation_id, timeout_seconds):
            model.state_unknown = True
            raise TimeoutError("remote task may still be running")
        def unproven_restore(snapshot):
            model.restore_calls += 1
            raise RuntimeError("no cancellation fence is available")
        model.evaluate = uncertain
        model.restore = unproven_restore
        result = scalar_group(model).solve({"x": 1})
        self.assertEqual(result.status, "state_unknown")
        self.assertIsNone(result.state)
        self.assertFalse(result.restored)
        self.assertEqual(model.restore_calls, 1)

    def test_stateless_uncertain_commit_can_recover_only_with_quiescence(self):
        model = MemoryAdapter(lambda inputs: {"out": 1}, state_mode="stateless")
        model.state_unknown = False
        def uncertain_commit(_evaluation_id):
            model.state_unknown = True
            raise TimeoutError("commit outcome unknown")
        def proven_restore(snapshot):
            model.restore_calls += 1
            model.state_unknown = False  # stands for a verified remote fence
        model.commit = uncertain_commit
        model.restore = proven_restore
        result = scalar_group(model).solve({"x": 1})
        self.assertEqual(result.status, "failed")
        self.assertTrue(result.restored)
        self.assertTrue(result.to_dict()["state_known"])
        self.assertFalse(result.committed)
        self.assertEqual(model.restore_calls, 1)

    def test_restore_returning_with_unknown_flag_is_not_recovery(self):
        model = MemoryAdapter(lambda inputs: {"out": 1}, state_mode="stateless")
        model.state_unknown = False
        def uncertain_commit(_evaluation_id):
            model.state_unknown = True
            raise TimeoutError("commit outcome unknown")
        model.commit = uncertain_commit
        # MemoryAdapter.restore returns, but does not clear the uncertainty flag.
        result = scalar_group(model).solve({"x": 1})
        self.assertEqual(result.status, "state_unknown")
        self.assertFalse(result.restored)
        self.assertIn("model", result.rollback_errors)

    def test_initial_unknown_session_with_no_checkpoint_is_not_clean(self):
        class UncertainError(RuntimeError):
            state_unknown = True
        model = MemoryAdapter(lambda inputs: {"out": 1}, state_mode="stateless")
        def unavailable():
            raise UncertainError("old trial is still in flight")
        model.checkpoint = unavailable
        result = scalar_group(model).solve({"x": 1})
        self.assertEqual(result.status, "state_unknown")
        self.assertFalse(result.restored)
        self.assertEqual(model.seen_states, [])

    def test_stateless_local_completed_timeout_has_known_state(self):
        def slow_local(_inputs):
            time.sleep(0.003)
            return {"out": 1}
        model = MemoryAdapter(slow_local, state_mode="stateless")
        result = scalar_group(model, config=sg.SolverConfig(model_timeout_seconds=0.001)).solve({"x": 1})
        self.assertEqual(result.status, "failed")
        self.assertTrue(result.restored)
        self.assertTrue(result.to_dict()["state_known"])
        self.assertEqual(model.restore_calls, 1)

    def test_group_deadline_is_not_renewed_for_each_model(self):
        first = MemoryAdapter(lambda inputs: {"out": 1})
        second = MemoryAdapter(lambda inputs: {"out": 1})
        first_commit = first.commit
        def slow_commit(evaluation_id):
            first_commit(evaluation_id)
            time.sleep(0.01)
        first.commit = slow_commit
        result = self._two_independent(first, second, sg.SolverConfig(timeout_seconds=0.005)).solve({"x": 1, "y": 1})
        self.assertEqual(result.reason, "time_budget_exhausted")
        self.assertFalse(result.committed)
        self.assertEqual(second.commit_calls, [])
        self.assertEqual((first.state, second.state), (7, 7))

    def test_unit_shape_and_nonfinite_outputs_are_rejected(self):
        cases = [({"out": 1}, {"out": "Pa"}),
                 ({"out": [1]}, {"out": "1"}),
                 ({"out": float("inf")}, {"out": "1"}),
                 ({"out": True}, {"out": "1"}),
                 ({}, {"out": "1"})]
        for outputs, units in cases:
            with self.subTest(outputs=outputs, units=units):
                model = MemoryAdapter(lambda _inputs, values=outputs: values, units=units)
                result = scalar_group(model).solve({"x": 0})
                self.assertEqual(result.status, "failed")
                self.assertTrue(result.restored)
                self.assertEqual(model.state, 7)
                json.dumps(result.to_dict(), allow_nan=False)

    def test_array_state_uses_exact_shape_and_is_json_safe(self):
        model = MemoryAdapter(lambda inputs: {"out": (np.asarray(inputs["input"]) * 0.5 + 1).tolist()},
                              units={"out": "Pa"})
        group = sg.SolverGroup(
            [sg.VariableSpec("pressure", "Pa", (2,), atol=1e-6, rtol=0)],
            [sg.NodeSpec("field", model, {"input": "pressure"}, {"out": "pressure"},
                         {"input": sg.PortSpec("Pa", (2,))}, {"out": sg.PortSpec("Pa", (2,))})],
            sg.SolverConfig(omega=1),
        )
        result = group.solve({"pressure": [0, 4]})
        self.assertEqual(result.status, "converged")
        np.testing.assert_allclose(result.state["pressure"], [2, 2], atol=1e-6)
        json.dumps(result.to_dict(), allow_nan=False)
        with self.assertRaises(ValueError):
            group.solve({"pressure": [[0, 4]]})

    def test_mixed_boolean_numeric_arrays_cannot_be_coerced(self):
        model = MemoryAdapter(lambda inputs: {"out": [True, 1.0]}, units={"out": "Pa"})
        group = sg.SolverGroup(
            [sg.VariableSpec("pressure", "Pa", (2,))],
            [sg.NodeSpec("field", model, {"input": "pressure"}, {"out": "pressure"},
                         {"input": sg.PortSpec("Pa", (2,))}, {"out": sg.PortSpec("Pa", (2,))})],
        )
        for value in ([True, 1.0], [np.bool_(False), 1.0]):
            with self.subTest(value=value), self.assertRaises(ValueError):
                group.solve({"pressure": value})
        self.assertEqual(model.seen_states, [])
        result = group.solve({"pressure": [0.0, 0.0]})
        self.assertEqual(result.status, "failed")
        self.assertTrue(result.restored)
        self.assertIn("Boolean", result.error)
        with self.assertRaises(ValueError):
            sg._array([[1.0, True]], sg.PortSpec("1", (1, 2)), "nested")

    def test_non_json_provenance_cannot_create_success(self):
        model = MemoryAdapter(lambda inputs: {"out": 1})
        model.provenance = {"bad": float("nan")}
        result = scalar_group(model).solve({"x": 1})
        self.assertEqual(result.status, "failed")
        self.assertTrue(result.restored)
        json.dumps(result.to_dict(), allow_nan=False)

    def test_missing_checkpoint_capability_is_rejected_before_execution(self):
        model = MemoryAdapter(lambda inputs: {"out": 1}, state_mode="unrestorable")
        result = scalar_group(model).solve({"x": 0})
        self.assertEqual(result.reason, "checkpoint_capability_required")
        self.assertEqual(model.seen_states, [])

    def test_hard_limits_and_definition_mismatches_fail_before_callbacks(self):
        model = MemoryAdapter(lambda inputs: {"out": 1})
        for config in (sg.SolverConfig(max_iterations=1001), sg.SolverConfig(max_evaluations=10001),
                       sg.SolverConfig(omega=0), sg.SolverConfig(timeout_seconds=float("inf"))):
            with self.subTest(config=config), self.assertRaises(ValueError):
                scalar_group(model, config=config)
        with self.assertRaises(ValueError):
            sg.SolverGroup([sg.VariableSpec("x", "Pa")],
                           [sg.NodeSpec("m", model, {"input": "x"}, {"out": "x"},
                                        {"input": sg.PortSpec("K")}, {"out": sg.PortSpec("Pa")})])
        with self.assertRaises(ValueError):
            sg.SolverGroup([sg.VariableSpec("x", "Pa", (65537,))],
                           [sg.NodeSpec("m", model, {"input": "x"}, {"out": "x"},
                                        {"input": sg.PortSpec("Pa", (65537,))},
                                        {"out": sg.PortSpec("Pa", (65537,))})])
        self.assertEqual(model.seen_states, [])


if __name__ == "__main__":
    unittest.main()
