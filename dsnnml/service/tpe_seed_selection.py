"""Read-only aggregate selection and fixed-seed delivery checkpoint evidence."""

import copy
from dataclasses import replace

from dsnnml.service.tpe_cnn_execution import _Deadline
from dsnnml.service.tpe_seed_retry_plan import (
    open_seeded_search,
    seeded_candidate_context,
    seeded_search_identity,
)


def inspect_seeded_selection(compiled, *, expected_journal_sha256, timeout_seconds,
                             cancellation_token=None):
    """Verify all committed seeds; select aggregate minimum, earliest tie.

    This is not a Run authority or export grant. The owner must pin the search,
    charge verification time, reserve delivery once and recheck authority. The
    delivered checkpoint is always the policy's predeclared seed, not the seed
    having the lowest observed loss. Neither training nor test evaluation runs.
    """
    if type(timeout_seconds) not in (int, float) or not 0 < timeout_seconds <= 3600:
        raise ValueError("invalid seeded selection timeout")
    local = {key: copy.deepcopy(value) for key, value in compiled.items() if key != "context"}
    token = _Deadline(timeout_seconds, cancellation_token or compiled["context"].cancellation_token)
    local["context"] = replace(compiled["context"], cancellation_token=token)
    search = open_seeded_search(local)
    def context(journal, seed):
        return seeded_candidate_context(local, journal, seed)
    before = search.verify(context)
    if before["sha256"] != expected_journal_sha256:
        raise ValueError("seeded selection differs from owner journal pin")
    if before["decision"]["status"] != "complete":
        raise ValueError("seeded selection requires complete search")
    history = before["state"]["history"]
    candidates, prior = [], 0
    seeds = local["repetitions"]["training_seeds"]
    delivery_seed = local["repetitions"]["delivery_seed"]
    delivery_index = seeds.index(delivery_seed)
    for index, event in enumerate(history):
        token.raise_if_requested("seeded_selection_candidate")
        if event["kind"] != "completed":
            continue
        pending = {**event, "kind": "pending", "value": None}
        journal = search._candidate([*history[:index], pending], prior)
        verified = journal.verify(lambda seed: context(journal, seed))
        state, plan = verified["state"], verified["plan"]
        if (plan["status"] != "completed" or plan["event"] != event
                or len(state["receipts"]) != len(seeds)
                or [row["seed"] for row in state["observations"]] != seeds):
            raise ValueError("seeded selection lacks complete ordered seed evidence")
        receipt = state["receipts"][delivery_index]
        if receipt["record"]["parameters"]["seed"] != delivery_seed:
            raise ValueError("seeded delivery receipt differs from fixed seed")
        candidates.append(dict(number=event["number"], aggregate_value=event["value"],
            mean=plan["mean"], population_std=plan["population_std"], worst=plan["worst"],
            seed_journal_sha256=verified["sha256"], seed_identity=journal.seed_identity,
            delivery_receipt=copy.deepcopy(receipt)))
        prior = verified["reserved_epochs"]
    if len(candidates) != local["spec"]["max_trials"]:
        raise ValueError("seeded selection requires all unique candidate receipts")
    selected = min(candidates, key=lambda value: (value["aggregate_value"], value["number"]))
    if search.verify(context) != before or seeded_search_identity(local) != search._storage.identity:
        raise ValueError("seeded selection changed during inspection")
    token.raise_if_requested("seeded_selection_complete")
    return dict(version="seeded-tpe-selection-v1", identity=search._storage.identity,
                journal_sha256=before["sha256"], selected_candidate_number=selected["number"],
                selected_trial=selected["number"] + 1, delivery_seed=delivery_seed,
                selected_seed_identity=selected["seed_identity"],
                selected_seed_journal_sha256=selected["seed_journal_sha256"],
                selected_receipt=selected["delivery_receipt"],
                selection_value=selected["aggregate_value"], aggregation=local["repetitions"]["aggregation"],
                objective="validation_standardized_mse", tie_break="earliest_proposal",
                candidates=[{k: v for k, v in item.items() if k not in {"delivery_receipt", "seed_identity"}}
                            for item in candidates],
                verification_elapsed_seconds=token.elapsed(), training_performed=False,
                test_used_for_selection=False, delivery_authorized=False)
