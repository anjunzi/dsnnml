"""Cost/independence/numerical evidence gates; fixtures are never real-run evidence."""

import copy
import json
import math
import unittest

from dsnnml.coupling.rom_decision import (
    ROMDecisionError,
    assess_rom_replacement,
    paired_error,
    rank_costs,
)


def _limits():
    return {"field_relative_l2": 0.02, "interface_relative_l2": 0.01,
            "qoi_relative_l2": 0.005, "mass_residual": 0.001, "energy_residual": 0.002,
            "minimum_end_to_end_speedup": 2.0}


def _case(case_id="validation-1", full_time=100.0, rom_time=20.0):
    return {"case_id": case_id, "full_run_id": "full-" + case_id,
            "rom_run_id": "rom-" + case_id, "paired_input_sha256": "a" * 64,
            "full_output_sha256": "b" * 64, "rom_output_sha256": "c" * 64,
            "full_coupled_converged": True, "rom_coupled_converged": True,
            "inside_operating_domain": True, "field_relative_l2": 0.01,
            "interface_relative_l2": 0.005, "qoi_relative_l2": 0.001,
            "mass_residual": 0.0001, "energy_residual": 0.0002,
            "full_total_seconds": full_time, "rom_total_seconds": rom_time}


def _evidence():
    # This is a deliberately supplied test attestation. The assessor must retain
    # evidence_is_caller_supplied and must never claim it ran these named solvers.
    return {"reference_model_id": "fixture-full", "reference_model_version": "v1",
            "rom_id": "fixture-rom", "rom_version": "v2", "mesh_sha256": "1" * 64,
            "dataset_sha256": "2" * 64, "validation_report_sha256": "3" * 64,
            "operating_domain": {"altitude_m": [0.0, 10000.0], "mach": [0.2, 0.8]},
            "reference_source_kind": "real_solver", "reference_engineering_review": "accepted",
            "validation_split": "held_out", "training_case_ids": ["training-1", "training-2"],
            "out_of_domain_detection_tested": True, "fallback_to_full_model_tested": True,
            "cases": [_case()]}


class CostRankingTests(unittest.TestCase):
    def test_rank_uses_total_measured_cost_not_single_call_mean(self):
        result = rank_costs([
            {"node_id": "slow_once", "elapsed_seconds": 60.0, "evaluations": 1, "source_kind": "real_solver"},
            {"node_id": "cheap_often", "elapsed_seconds": 300.0, "evaluations": 100, "source_kind": "real_solver"},
            {"node_id": "operator", "elapsed_seconds": 40.0, "evaluations": 100, "source_kind": "operator"},
        ])
        self.assertEqual([x["node_id"] for x in result["models"]], ["cheap_often", "slow_once", "operator"])
        self.assertEqual(result["total_measured_model_seconds"], 400.0)
        self.assertEqual(result["models"][0]["measured_cost_fraction"], 0.75)
        self.assertEqual(result["models"][0]["mean_call_seconds"], 3.0)
        self.assertFalse(result["includes_orchestration_overhead"])
        self.assertFalse(result["automatic_replacement"])

    def test_only_measured_real_solver_is_candidate_for_study(self):
        kinds = ["real_solver", "reference", "simulation", "operator", "rom", "unknown"]
        result = rank_costs([{"node_id": kind, "elapsed_seconds": 10.0, "evaluations": 2,
                              "source_kind": kind} for kind in kinds])
        self.assertEqual([row["node_id"] for row in result["models"] if row["rom_candidate_for_study"]],
                         ["real_solver"])

    def test_real_model_without_evaluation_is_not_candidate(self):
        result = rank_costs([{"node_id": "not_run", "elapsed_seconds": 0.0, "evaluations": 0,
                              "source_kind": "real_solver"}])
        self.assertEqual(result["status"], "not_evaluated")
        self.assertFalse(result["models"][0]["rom_candidate_for_study"])
        self.assertIsNone(result["models"][0]["mean_call_seconds"])

    def test_missing_costs_are_not_invented_as_zero(self):
        result = rank_costs([])
        self.assertEqual(result["status"], "not_evaluated")
        self.assertEqual(result["reason"], "MEASURED_COSTS_MISSING")
        with self.assertRaises(ROMDecisionError):
            rank_costs([{"node_id": "missing_time", "evaluations": 1, "source_kind": "real_solver"}])

    def test_duplicate_or_invalid_cost_rows_are_rejected(self):
        row = {"node_id": "full", "elapsed_seconds": 1.0, "evaluations": 1, "source_kind": "real_solver"}
        for rows in [[row, row], [dict(row, elapsed_seconds=-1)], [dict(row, elapsed_seconds=float("nan"))],
                     [dict(row, evaluations=True)], [dict(row, evaluations=1.0)], [dict(row, source_kind="")]]:
            with self.subTest(rows=rows), self.assertRaises(ROMDecisionError):
                rank_costs(rows)

    def test_non_mapping_cost_row_is_structured_error(self):
        for row in [None, [], "model", 42]:
            with self.subTest(row=row), self.assertRaises(ROMDecisionError):
                rank_costs([row])

    def test_huge_integer_cost_and_call_count_are_structured_errors(self):
        for field in ["elapsed_seconds", "evaluations"]:
            row = {"node_id": "full", "elapsed_seconds": 1.0, "evaluations": 1, "source_kind": "real_solver"}
            row[field] = 10 ** 500
            with self.subTest(field=field), self.assertRaises(ROMDecisionError):
                rank_costs([row])

    def test_aggregate_cost_overflow_is_structured_error(self):
        with self.assertRaises(ROMDecisionError):
            rank_costs([{"node_id": name, "elapsed_seconds": 1e308, "evaluations": 1,
                         "source_kind": "real_solver"} for name in ["a", "b"]])


class PairedPhysicalErrorTests(unittest.TestCase):
    def test_observations_preserve_absolute_physical_error(self):
        result = paired_error([100000.0, 200000.0], [100100.0, 199900.0], scale_floor=1.0)
        self.assertEqual(result["max_absolute_error"], 100.0)  # Pa, not standardized network units.
        self.assertAlmostEqual(result["relative_l2"], math.sqrt(20000.0) / math.sqrt(5e10))

    def test_identical_zero_reference_has_zero_error(self):
        result = paired_error([0, 0], [0, 0], scale_floor=0.001)
        self.assertEqual(result, {"relative_l2": 0.0, "max_absolute_error": 0.0})

    def test_zero_reference_uses_explicit_physical_scale_floor(self):
        result = paired_error([0.0], [2.0], scale_floor=10.0)
        self.assertEqual(result["relative_l2"], 0.2)
        self.assertEqual(result["max_absolute_error"], 2.0)

    def test_pair_shape_nonfinite_and_huge_integer_are_rejected(self):
        for reference, candidate in [([1], [1, 2]), ([], []), ([float("nan")], [1]),
                                     ([1], [float("inf")]), ([10 ** 500], [1])]:
            with self.subTest(reference=reference, candidate=candidate), self.assertRaises(ROMDecisionError):
                paired_error(reference, candidate, scale_floor=1.0)

    def test_error_overflow_is_structured(self):
        for reference, candidate, floor in [([-1e308], [1e308], 1.0), ([0.0], [1e308], 1e-308)]:
            with self.subTest(reference=reference, floor=floor), self.assertRaises(ROMDecisionError):
                paired_error(reference, candidate, scale_floor=floor)

    def test_scale_floor_must_be_explicit_positive_finite(self):
        for floor in [0.0, -1.0, float("nan"), True, 10 ** 500]:
            with self.subTest(floor=str(floor)[:30]), self.assertRaises(ROMDecisionError):
                paired_error([1], [2], scale_floor=floor)


class ROMDecisionTests(unittest.TestCase):
    def assess(self, evidence=None, thresholds=None):
        return assess_rom_replacement(evidence=_evidence() if evidence is None else evidence,
                                      thresholds=_limits() if thresholds is None else thresholds)

    def test_success_is_only_candidate_for_review_never_automatic_replacement(self):
        result = self.assess()
        self.assertEqual(result["status"], "candidate_for_review")
        self.assertEqual(result["next_action"], "engineering_review_before_registration")
        self.assertTrue(result["evidence_is_caller_supplied"])
        self.assertFalse(result["automatic_replacement"])
        self.assertEqual(result["measured_end_to_end_speedup"], 5.0)
        self.assertEqual(result["missing_evidence"], [])
        self.assertEqual(result["failed_checks"], [])
        json.dumps(result, allow_nan=False)

    def test_assessment_does_not_mutate_evidence_or_thresholds(self):
        evidence, thresholds = _evidence(), _limits()
        original_evidence, original_thresholds = copy.deepcopy(evidence), copy.deepcopy(thresholds)
        self.assess(evidence, thresholds)
        self.assertEqual(evidence, original_evidence)
        self.assertEqual(thresholds, original_thresholds)

    def test_all_five_error_limits_and_speedup_must_be_explicit(self):
        for name in _limits():
            thresholds = _limits()
            del thresholds[name]
            with self.subTest(name=name), self.assertRaises(ROMDecisionError):
                self.assess(thresholds=thresholds)
        with self.assertRaises(ROMDecisionError):
            self.assess(thresholds=dict(_limits(), undeclared_error=0.01))

    def test_error_thresholds_nonnegative_speedup_strictly_above_one(self):
        for name, value in [("field_relative_l2", -1), ("mass_residual", float("nan")),
                            ("qoi_relative_l2", True), ("energy_residual", 10 ** 500),
                            ("minimum_end_to_end_speedup", 1.0)]:
            with self.subTest(name=name), self.assertRaises(ROMDecisionError):
                self.assess(thresholds=dict(_limits(), **{name: value}))

    def test_reference_and_simulation_never_become_rom_candidates(self):
        for kind in ["reference", "simulation", "rom", "operator", "unknown", None]:
            evidence = _evidence()
            evidence["reference_source_kind"] = kind
            with self.subTest(kind=kind):
                result = self.assess(evidence)
                self.assertEqual(result["status"], "not_evaluated")
                self.assertIn("verified_real_solver_reference", result["missing_evidence"])
                self.assertFalse(result["automatic_replacement"])

    def test_missing_real_reference_cost_is_not_inferred(self):
        evidence = _evidence()
        del evidence["cases"][0]["full_total_seconds"]
        result = self.assess(evidence)
        self.assertEqual(result["status"], "not_evaluated")
        self.assertIsNone(result["measured_end_to_end_speedup"])
        self.assertIn("cases.validation-1.full_total_seconds", result["missing_evidence"])

    def test_empty_evidence_reports_all_required_evidence_without_default_success(self):
        result = self.assess({})
        self.assertEqual(result["status"], "not_evaluated")
        self.assertIsNone(result["maximum_errors"])
        self.assertEqual(result["paired_case_count"], 0)
        for key in ["reference_model_id", "paired_cases", "operating_domain",
                    "verified_real_solver_reference", "independent_held_out_split",
                    "fallback_to_full_model_tested"]:
            self.assertIn(key, result["missing_evidence"])

    def test_missing_identity_run_or_hash_blocks_candidate(self):
        for key in ["full_run_id", "rom_run_id", "paired_input_sha256", "full_output_sha256", "rom_output_sha256"]:
            evidence = _evidence()
            del evidence["cases"][0][key]
            with self.subTest(key=key):
                result = self.assess(evidence)
                self.assertEqual(result["status"], "not_evaluated")
                self.assertIn("cases.validation-1." + key, result["missing_evidence"])
        for key in ["mesh_sha256", "dataset_sha256", "validation_report_sha256"]:
            evidence = _evidence()
            del evidence[key]
            with self.subTest(key=key):
                self.assertEqual(self.assess(evidence)["status"], "not_evaluated")

    def test_malformed_sha256_is_rejected_not_treated_as_evidence(self):
        evidence = _evidence()
        evidence["mesh_sha256"] = "ABC" * 20
        with self.assertRaises(ROMDecisionError):
            self.assess(evidence)
        evidence = _evidence()
        evidence["cases"][0]["paired_input_sha256"] = "z" * 64
        with self.assertRaises(ROMDecisionError):
            self.assess(evidence)

    def test_duplicate_validation_cases_are_rejected(self):
        evidence = _evidence()
        evidence["cases"].append(copy.deepcopy(evidence["cases"][0]))
        with self.assertRaises(ROMDecisionError):
            self.assess(evidence)

    def test_training_validation_leakage_rejects_candidate(self):
        evidence = _evidence()
        evidence["training_case_ids"].append("validation-1")
        result = self.assess(evidence)
        self.assertEqual(result["status"], "rejected")
        self.assertIn("TRAIN_TEST_OVERLAP:validation-1", result["failed_checks"])
        self.assertEqual(result["next_action"], "retain_full_model")

    def test_non_mapping_case_is_structured_error(self):
        for case in [None, "case", 42, []]:
            evidence = _evidence()
            evidence["cases"] = [case]
            with self.subTest(case=case), self.assertRaises(ROMDecisionError):
                self.assess(evidence)

    def test_every_error_metric_can_reject_even_when_speedup_is_high(self):
        for name in ["field_relative_l2", "interface_relative_l2", "qoi_relative_l2", "mass_residual", "energy_residual"]:
            evidence = _evidence()
            evidence["cases"][0][name] = _limits()[name] * 2.0
            with self.subTest(name=name):
                result = self.assess(evidence)
                self.assertEqual(result["status"], "rejected")
                self.assertIn(name.upper() + ":validation-1", result["failed_checks"])

    def test_missing_metric_prevents_validation(self):
        evidence = _evidence()
        del evidence["cases"][0]["energy_residual"]
        result = self.assess(evidence)
        self.assertEqual(result["status"], "not_evaluated")
        self.assertIn("cases.validation-1.energy_residual", result["missing_evidence"])

    def test_nonfinite_or_huge_error_metrics_are_rejected(self):
        for value in [float("nan"), float("inf"), -1.0, True, 10 ** 500]:
            evidence = _evidence()
            evidence["cases"][0]["field_relative_l2"] = value
            with self.subTest(value=str(value)[:30]), self.assertRaises(ROMDecisionError):
                self.assess(evidence)

    def test_insufficient_whole_loop_speedup_rejects_candidate(self):
        evidence = _evidence()
        evidence["cases"][0]["rom_total_seconds"] = 75.0
        result = self.assess(evidence)
        self.assertEqual(result["status"], "rejected")
        self.assertIn("INSUFFICIENT_END_TO_END_SPEEDUP", result["failed_checks"])
        self.assertAlmostEqual(result["measured_end_to_end_speedup"], 100.0 / 75.0)

    def test_timing_aggregates_complete_case_cost_not_average_of_ratios(self):
        evidence = _evidence()
        evidence["cases"] = [_case("small", full_time=10, rom_time=1),
                             _case("large", full_time=100, rom_time=40)]
        result = self.assess(evidence)
        self.assertEqual(result["status"], "candidate_for_review")
        self.assertAlmostEqual(result["measured_end_to_end_speedup"], 110.0 / 41.0)
        self.assertEqual(result["case_speedups"], [{"case_id": "small", "end_to_end_speedup": 10.0},
                                                 {"case_id": "large", "end_to_end_speedup": 2.5}])

    def test_invalid_timing_or_overflow_is_structured_error(self):
        for full_time, rom_time in [(0, 1), (1, 0), (float("nan"), 1), (10 ** 500, 1), (1e308, 1e-308)]:
            evidence = _evidence()
            evidence["cases"] = [_case(full_time=full_time, rom_time=rom_time)]
            with self.subTest(full_time=str(full_time)[:30], rom_time=rom_time), self.assertRaises(ROMDecisionError):
                self.assess(evidence)
        evidence = _evidence()
        evidence["cases"] = [_case("a", 1e308, 1e307), _case("b", 1e308, 1e307)]
        with self.assertRaises(ROMDecisionError):
            self.assess(evidence)

    def test_coupled_convergence_and_domain_checks_are_required(self):
        for key in ["full_coupled_converged", "rom_coupled_converged", "inside_operating_domain"]:
            evidence = _evidence()
            evidence["cases"][0][key] = False
            with self.subTest(key=key):
                result = self.assess(evidence)
                self.assertEqual(result["status"], "rejected")
                self.assertIn(key.upper() + ":validation-1", result["failed_checks"])

    def test_missing_ood_fallback_and_engineering_review_cannot_pass(self):
        for key in ["out_of_domain_detection_tested", "fallback_to_full_model_tested", "reference_engineering_review"]:
            evidence = _evidence()
            del evidence[key]
            with self.subTest(key=key):
                result = self.assess(evidence)
                self.assertEqual(result["status"], "not_evaluated")
                self.assertIn(key, result["missing_evidence"])


if __name__ == "__main__":
    unittest.main()
