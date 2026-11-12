"""Read-only numerical seed replay cost; not stopped-source or retry authority."""

from dsnnml._paths import io_path
from dsnnml.service.cnn_search_evidence import checkpoint_snapshot
from dsnnml.service.tpe_cnn_evidence import cnn_progress


def inspect_seed_replay_cost(search, context_for_candidate_seed, *, cancellation_token=None,
                             inherited_replay_reserved_epochs=0):
    """Inspect every reserved seed, charging all not-fully-completed epochs.

    A missing checkpoint is not zero progress and never authorizes a restart.
    The caller must separately prove stopped ownership and reserve this cost
    atomically against cumulative ancestry before importing or dispatching.
    """
    if type(inherited_replay_reserved_epochs) is not int or inherited_replay_reserved_epochs < 0:
        raise ValueError("inherited seed replay reserve must be a nonnegative integer")

    def check():
        if cancellation_token is not None:
            cancellation_token.raise_if_requested("tpe_seed_replay_cost")

    check()
    before = search.verify(context_for_candidate_seed)
    history = before["state"]["history"]
    prior, extra, seeds, pins = 0, inherited_replay_reserved_epochs, [], []
    for index, event in enumerate(history):
        check()
        if event["kind"] not in {"pending", "completed"}:
            continue
        pending = {**event, "kind": "pending", "value": None}
        journal = search._candidate([*history[:index], pending], prior)
        if not io_path(journal._storage.directory).exists():
            continue
        snapshot = journal.read()
        pins.append((journal, snapshot))
        state = snapshot["state"]
        for seed_index, reservation in enumerate(state["reservations"]):
            check()
            seed = reservation["parameters"]["seed"]
            context = context_for_candidate_seed(journal, seed)
            receipt = state["receipts"][seed_index] if seed_index < len(state["receipts"]) else None
            attempt = journal._storage.directory.parent / f"seed-{seed:010d}"
            evidence = cnn_progress(journal.seed_identity, pending, context, attempt,
                                    expected=receipt["checkpoint"] if receipt else None)
            if evidence["candidate"] != reservation:
                raise ValueError("seed progress differs from reservation")
            progress = evidence["progress"]
            cost = progress["total_epochs"] - progress["completed_epoch"]
            if receipt is not None and (cost != 0 or progress["best_epoch"] != receipt["record"]["best_epoch"]
                                        or progress["best_val_loss"] != receipt["record"]["best_val_loss"]):
                raise ValueError("seed committed observation differs from progress")
            extra += cost
            seeds.append(dict(number=event["number"], seed=seed, **evidence,
                              additional_reserved_epochs=cost))
        prior = snapshot["reserved_epochs"]
    total = before["reserved_epochs"] + extra
    if total > search.contract["max_reserved_epochs"]:
        raise TimeoutError("seed replay exceeds cumulative epoch budget")
    if search.read() != before or any(journal.read() != snapshot for journal, snapshot in pins):
        raise ValueError("seed source changed during replay inspection")
    for journal, snapshot in pins:
        event = journal.contract["history"][-1]
        for item in seeds:
            if item["number"] != event["number"]:
                continue
            context = context_for_candidate_seed(journal, item["seed"])
            checkpoint_snapshot(journal._storage.directory.parent / f"seed-{item['seed']:010d}",
                event["number"] + 1, context.component, context.node_id, item["progress"]["total_epochs"],
                expected=item["checkpoint"], cancellation_token=cancellation_token, require_completed=False)
    check()
    return dict(version="tpe-seed-replay-cost-v1", search_sha256=before["sha256"],
                seed_journal_pins=[dict(number=j.contract["history"][-1]["number"], sha256=s["sha256"])
                                   for j, s in pins], seeds=seeds,
                prior_reserved_epochs=before["reserved_epochs"], replay_reserved_epochs=extra,
                planned_reserved_epochs=total, recovery_authorized=False, reservation_performed=False,
                pending_checks=["stopped_source_authority", "ancestry_budget_reservation",
                                "checkpoint_import", "dispatch_recheck"])
