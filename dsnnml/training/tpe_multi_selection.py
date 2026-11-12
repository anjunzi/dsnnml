"""Pure multi-objective TPE ranking; journal values are not numerical proof."""

import copy

from dsnnml.training.hpo import Trial, _pareto_front
from dsnnml.training.tpe_replay import next_tpe_event


def summarize_tpe_multi_objective(spec, history, *, cancellation_token=None):
    """Replay a complete search and rank its observed vectors without training.

    This interface cannot authorize delivery: callers must authenticate every
    observation against checkpoint/model/data evidence, charge verification time,
    and revalidate authoritative state separately before exporting the selection.
    """
    if not isinstance(spec, dict) or spec.get("version") != "finite-tpe-multi-objective-replay-v1":
        raise ValueError("TPE vector selection requires the explicit multi-objective contract")
    spec, history = copy.deepcopy(spec), copy.deepcopy(history)
    if next_tpe_event(spec, history, cancellation_token=cancellation_token)["status"] != "complete":
        raise ValueError("TPE vector selection requires complete search, not partial or exhausted history")
    objective = spec["multi_objective"]
    completed = [item for item in history if item["kind"] == "completed"]
    trials = [Trial({"trial": item["number"] + 1}, tuple(item["value"])) for item in completed]
    front = _pareto_front(trials, ["minimize", "minimize"])
    front_numbers = [item.params["trial"] for item in front]
    groups = [{"trial": item["number"] + 1,
               "objective_values": dict(zip(objective["objectives"], item["value"]))}
              for item in completed]
    selected = min(
        (item for item in groups if item["trial"] in front_numbers),
        key=lambda item: tuple(item["objective_values"][name]
                               for name in objective["selection"]["priority"]) + (item["trial"],))
    if cancellation_token is not None:
        cancellation_token.raise_if_requested("tpe_multi_selection_complete")
    return {
        "version": "tpe-multi-objective-ranking-v1",
        "identity": completed[0]["identity"],
        "objectives": objective["objectives"],
        "directions": ["minimize", "minimize"],
        "selection": objective["selection"],
        "tie_break": "earliest_proposal",
        "candidate_groups": groups,
        "pareto_trials": front_numbers,
        "selected_trial": selected["trial"],
        "selection_values": selected["objective_values"],
        "numerical_evidence_verified": False,
        "training_performed": False,
        "delivery_authorized": False,
    }
