"""Cost ranking and evidence gates for a *proposed* ROM replacement.

These functions never switch a registered model and never infer validation from
POD retained energy or a solver's own ``converged`` flag.  Thresholds are explicit
engineering inputs.  A successful gate remains a recommendation for review.
"""
from __future__ import annotations

import math
from typing import Any, Dict, List, Mapping, Sequence

import numpy as np


class ROMDecisionError(ValueError):
    """An invalid or inconsistent evidence bundle."""


def _number(value, name, *, positive=False):
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ROMDecisionError("%s must be a finite number" % name)
    try:
        value = float(value)
    except OverflowError as exc:
        raise ROMDecisionError("%s is too large" % name) from exc
    if not math.isfinite(value) or value < 0 or (positive and value == 0):
        raise ROMDecisionError("%s is outside its finite nonnegative range" % name)
    return value


def rank_costs(costs: Sequence[Mapping[str, Any]]) -> Dict[str, Any]:
    """Rank measured per-model whole-loop cost; never rank missing data as zero.

    ``elapsed_seconds`` includes that model's solve, transfer, validation and
    failed calls, as observed by the orchestrator.  It is not GPU kernel time.
    """
    if not costs:
        return {"status": "not_evaluated", "reason": "MEASURED_COSTS_MISSING", "models": []}
    rows, seen = [], set()
    for entry in costs:
        if not isinstance(entry, Mapping):
            raise ROMDecisionError("each cost record must be an object")
        name = entry.get("node_id")
        if not isinstance(name, str) or not name or name in seen:
            raise ROMDecisionError("node_id must be unique and nonempty")
        seen.add(name)
        seconds = _number(entry.get("elapsed_seconds"), "elapsed_seconds")
        calls = entry.get("evaluations")
        if type(calls) is not int or not 0 <= calls <= 1_000_000_000:
            raise ROMDecisionError("evaluations must match the measured calls")
        kind = entry.get("source_kind")
        if kind not in {"real_solver", "reference", "simulation", "operator", "rom", "unknown"}:
            raise ROMDecisionError("source_kind must be explicit")
        rows.append({"node_id": name, "source_kind": kind,
                     "elapsed_seconds": seconds, "evaluations": calls,
                     "mean_call_seconds": seconds / calls if calls else None})
    try:
        total = math.fsum(row["elapsed_seconds"] for row in rows)
    except OverflowError as exc:
        raise ROMDecisionError("total measured cost overflowed") from exc
    if not math.isfinite(total):
        raise ROMDecisionError("total measured cost overflowed")
    for row in rows:
        row["measured_cost_fraction"] = row["elapsed_seconds"] / total if total else None
        row["rom_candidate_for_study"] = row["source_kind"] == "real_solver" and row["evaluations"] > 0
    return {"status": "measured" if total else "not_evaluated",
            "total_measured_model_seconds": total,
            "includes_orchestration_overhead": False,
            "models": sorted(rows, key=lambda row: -row["elapsed_seconds"]),
            "automatic_replacement": False}


def paired_error(reference, candidate, *, scale_floor: float) -> Dict[str, float]:
    """Finite, physical-space errors for equal-shape paired observations."""
    floor = _number(scale_floor, "scale_floor", positive=True)
    try:
        a, b = np.asarray(reference, dtype=np.float64), np.asarray(candidate, dtype=np.float64)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ROMDecisionError("paired observations must be numeric arrays") from exc
    if a.shape != b.shape or a.size == 0 or a.size > 1_000_000:
        raise ROMDecisionError("paired observations require equal nonempty bounded shapes")
    if not np.isfinite(a).all() or not np.isfinite(b).all():
        raise ROMDecisionError("paired observations must be finite")
    with np.errstate(over="raise", invalid="raise", divide="raise"):
        try:
            difference = b - a
            # Rescaling avoids overflow in the L2 reduction itself.
            scale = max(float(np.max(np.abs(a))), float(np.max(np.abs(b))), floor)
            relative_l2 = float(np.linalg.norm(difference / scale) /
                                max(float(np.linalg.norm(a / scale)), floor / scale))
            maximum = float(np.max(np.abs(difference)))
        except FloatingPointError as exc:
            raise ROMDecisionError("paired error overflowed") from exc
    if not math.isfinite(relative_l2) or not math.isfinite(maximum):
        raise ROMDecisionError("paired error overflowed")
    return {"relative_l2": relative_l2, "max_absolute_error": maximum}


def assess_rom_replacement(*, evidence: Mapping[str, Any],
                           thresholds: Mapping[str, float]) -> Dict[str, Any]:
    """Evaluate supplied independent paired-case evidence, without deployment.

    A caller cannot turn missing real-model or closed-loop evidence into a pass.
    External review and signatures remain the platform's responsibility; IDs and
    hashes recorded here make evidence traceable, not independently authentic.
    """
    if not isinstance(evidence, Mapping) or not isinstance(thresholds, Mapping):
        raise ROMDecisionError("evidence and thresholds must be objects")
    limits = {name: _number(value, name) for name, value in thresholds.items()}
    required_limits = {"field_relative_l2", "interface_relative_l2",
                       "qoi_relative_l2", "mass_residual", "energy_residual",
                       "minimum_end_to_end_speedup"}
    if set(limits) != required_limits or limits["minimum_end_to_end_speedup"] <= 1:
        raise ROMDecisionError("provide exactly five error limits and a speedup limit > 1")
    missing, failed = [], []
    for name in ("reference_model_id", "reference_model_version", "rom_id", "rom_version",
                 "mesh_sha256", "dataset_sha256", "validation_report_sha256"):
        if not isinstance(evidence.get(name), str) or not evidence[name].strip():
            missing.append(name)
    domain = evidence.get("operating_domain")
    if not isinstance(domain, dict) or not domain:
        missing.append("operating_domain")
    else:
        for name, interval in domain.items():
            if not isinstance(name, str) or not name or not isinstance(interval, list) or len(interval) != 2:
                raise ROMDecisionError("operating_domain must map named parameters to [lower, upper]")
            try:
                valid = all(type(v) in (int, float) and math.isfinite(float(v)) for v in interval)
            except OverflowError as exc:
                raise ROMDecisionError("operating-domain bound overflowed") from exc
            if not valid or interval[0] > interval[1]:
                raise ROMDecisionError("operating-domain bounds must be finite and ordered")
    for name in ("mesh_sha256", "dataset_sha256", "validation_report_sha256"):
        digest = evidence.get(name)
        if digest and (not isinstance(digest, str) or len(digest) != 64 or
                       any(c not in "0123456789abcdef" for c in digest)):
            raise ROMDecisionError("%s must be a lowercase SHA-256" % name)
    if evidence.get("reference_source_kind") != "real_solver":
        missing.append("verified_real_solver_reference")
    # These records are supplied attestations, not claims that this function ran
    # an unseen solver or authenticated a third-party validation report.
    if evidence.get("reference_engineering_review") != "accepted":
        missing.append("reference_engineering_review")
    if evidence.get("validation_split") != "held_out":
        missing.append("independent_held_out_split")
    training = evidence.get("training_case_ids")
    cases = evidence.get("cases")
    if not isinstance(training, list) or not training or not all(isinstance(x, str) and x for x in training):
        missing.append("training_case_ids")
        training = []
    if not isinstance(cases, list) or not cases:
        missing.append("paired_cases")
        cases = []
    for key in ("out_of_domain_detection_tested", "fallback_to_full_model_tested"):
        if evidence.get(key) is not True:
            missing.append(key)
    maxima = {name: None for name in required_limits if name != "minimum_end_to_end_speedup"}
    full_seconds = rom_seconds = 0.0
    seen = set()
    case_speedups = []
    for case in cases:
        if not isinstance(case, Mapping):
            raise ROMDecisionError("each paired case must be an object")
        cid = case.get("case_id")
        if not isinstance(cid, str) or not cid or cid in seen:
            raise ROMDecisionError("paired case IDs must be nonempty and unique")
        seen.add(cid)
        for key in ("full_run_id", "rom_run_id", "paired_input_sha256", "full_output_sha256", "rom_output_sha256"):
            identity = case.get(key)
            if not isinstance(identity, str) or not identity.strip():
                missing.append("cases.%s.%s" % (cid, key))
            elif key.endswith("sha256") and (len(identity) != 64 or any(c not in "0123456789abcdef" for c in identity)):
                raise ROMDecisionError("%s must be a lowercase SHA-256" % key)
        if cid in training:
            failed.append("TRAIN_TEST_OVERLAP:" + cid)
        for key in ("full_coupled_converged", "rom_coupled_converged", "inside_operating_domain"):
            if case.get(key) is not True:
                failed.append("%s:%s" % (key.upper(), cid))
        for name in maxima:
            if name not in case:
                missing.append("cases.%s.%s" % (cid, name))
                continue
            metric = _number(case[name], name)
            maxima[name] = metric if maxima[name] is None else max(maxima[name], metric)
            if metric > limits[name]:
                failed.append("%s:%s" % (name.upper(), cid))
        for name in ("full_total_seconds", "rom_total_seconds"):
            if name not in case:
                missing.append("cases.%s.%s" % (cid, name))
        if "full_total_seconds" in case and "rom_total_seconds" in case:
            full_time = _number(case["full_total_seconds"], "full_total_seconds", positive=True)
            rom_time = _number(case["rom_total_seconds"], "rom_total_seconds", positive=True)
            full_seconds += full_time
            rom_seconds += rom_time
            ratio = full_time / rom_time
            if not math.isfinite(ratio):
                raise ROMDecisionError("per-case speedup overflowed")
            case_speedups.append({"case_id": cid, "end_to_end_speedup": ratio})
    if not math.isfinite(full_seconds) or not math.isfinite(rom_seconds):
        raise ROMDecisionError("aggregate timing overflowed")
    speedup = full_seconds / rom_seconds if rom_seconds > 0 else None
    if speedup is not None and not math.isfinite(speedup):
        raise ROMDecisionError("speedup overflowed")
    if speedup is not None and speedup < limits["minimum_end_to_end_speedup"]:
        failed.append("INSUFFICIENT_END_TO_END_SPEEDUP")
    status = "not_evaluated" if missing else ("rejected" if failed else "candidate_for_review")
    return {"schema_version": "1.0", "status": status,
            "missing_evidence": sorted(set(missing)), "failed_checks": sorted(set(failed)),
            "paired_case_count": len(cases), "maximum_errors": maxima if cases else None,
            "measured_end_to_end_speedup": speedup,
            "case_speedups": case_speedups,
            "thresholds": limits, "evidence_is_caller_supplied": True,
            "automatic_replacement": False,
            "next_action": "collect_real_model_and_independent_validation_evidence" if missing else
                ("retain_full_model" if failed else "engineering_review_before_registration")}
