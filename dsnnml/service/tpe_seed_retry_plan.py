"""Immutable-order seeded search reconstruction and read-only recovery planning."""

import hashlib
from dataclasses import replace
from pathlib import Path

from dsnnml.service.node_runner import NodeRuntimeResources
from dsnnml.service.tpe_cnn_evidence import candidate_fingerprint
from dsnnml.service.tpe_cnn_execution import _Deadline, _with_parameters, tpe_search_identity
from dsnnml.service.tpe_order_contract import prepare_seeded_tpe_order
from dsnnml.service.tpe_seed_authority import inspect_seeded_retry_source
from dsnnml.service.tpe_seed_replay_cost import inspect_seed_replay_cost
from dsnnml.service.tpe_seed_search import TPESeedSearch
from dsnnml.training.tpe_replay import _encoded


def seeded_search_identity(compiled):
    base, _ = tpe_search_identity(compiled["context"], compiled["spec"],
                                  compiled["timeout_seconds"], compiled["max_reserved_epochs"])
    files = list(Path(__file__).parent.glob("tpe_seed_*.py"))
    files += [Path(__file__).parents[1] / "training" / name
              for name in ("tpe_seed_observation.py", "seeded_hpo.py")]
    value = dict(contract="seeded-tpe-search-v1", base=base, repetitions=compiled["repetitions"],
                 implementation={p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(files)})
    return hashlib.sha256(_encoded(value).encode()).hexdigest()


def open_seeded_search(compiled):
    """Construct a journal handle without creating any directory."""
    return TPESeedSearch(compiled["context"].runtime.local_workspace() / "tpe/journal",
        seeded_search_identity(compiled), compiled["spec"], compiled["repetitions"],
        epochs=compiled["parameters"]["epochs"], max_reserved_epochs=compiled["max_reserved_epochs"])


def seeded_candidate_context(compiled, journal, seed):
    """Reconstruct exactly one owned seed context; its workspace must exist."""
    from dsnnml.service.cnn_execution import _parameters

    event = journal.contract["history"][-1]
    base = compiled["context"]
    if (journal._storage.identity != seeded_search_identity(compiled)
            or seed not in compiled["repetitions"]["training_seeds"] or type(seed) is not int):
        raise ValueError("seed context differs from compiled search")
    parameters = {**compiled["parameters"], **event["params"], "seed": seed}
    context = _with_parameters(base, parameters)
    parameters = _parameters(context)
    fingerprint = candidate_fingerprint(journal.seed_identity, event, parameters)
    workspace = journal._storage.directory.parent / f"seed-{seed:010d}" / f"trial-{event['number'] + 1:03d}"
    expected = base.runtime.local_workspace() / f"tpe/candidate-{event['number']:03d}/seed-{seed:010d}/trial-{event['number'] + 1:03d}"
    if workspace != expected:
        raise ValueError("seed context workspace differs from compiled Run")
    context = _with_parameters(context, parameters)
    return replace(context, execution_fingerprint=fingerprint,
                   envelope=replace(context.envelope, execution_fingerprint=fingerprint),
                   runtime=NodeRuntimeResources.from_local_workspace(base.runtime.run_id, workspace, device="cpu",
                       metadata={"defer_cnn_checkpoint_cleanup": True}))


def plan_seeded_retry(repository, jobs_root, source_id, child_id, *, cancellation_token=None, _verification_claim=None,
                      _closed_status=None):
    """Revalidate stopped authority, data, implementation and actual seed tensors.

    Returned evidence is ephemeral, not a reusable execution or budget token.
    Verification time is included; no files or repository records are committed.
    """
    token = _Deadline(3600, cancellation_token)
    authority = inspect_seeded_retry_source(repository, jobs_root, source_id, child_id,
        cancellation_token=token, _verification_claim=_verification_claim, _closed_status=_closed_status)
    token.seconds = authority["remaining_seconds"]
    source = repository.get_run_with_order(source_id)
    numerical_source = authority["stopped"].get("numerical_source_run_id", source_id)
    compiled = prepare_seeded_tpe_order(source["order"], Path(jobs_root) / numerical_source, numerical_source)
    if compiled["order_fingerprint"] != authority["order_fingerprint"]:
        raise ValueError("seeded source order changed before numerical inspection")
    compiled["context"].cancellation_token = token
    search = open_seeded_search(compiled)
    def context(journal, seed):
        return seeded_candidate_context(compiled, journal, seed)
    inherited = authority["stopped"].get("inherited_replay_reserved_epochs", 0)
    cost = inspect_seed_replay_cost(search, context, cancellation_token=token,
                                  inherited_replay_reserved_epochs=inherited)
    if (inspect_seeded_retry_source(repository, jobs_root, source_id, child_id,
            cancellation_token=token, _verification_claim=_verification_claim, _closed_status=_closed_status) != authority
            or repository.get_run_with_order(source_id) != source
            or seeded_search_identity(compiled) != search._storage.identity
            or inspect_seed_replay_cost(search, context, cancellation_token=token,
                                       inherited_replay_reserved_epochs=inherited) != cost):
        raise ValueError("seeded retry source changed during planning")
    token.raise_if_requested("seeded_retry_plan_complete")
    elapsed = token.elapsed()
    return dict(version="seeded-tpe-retry-plan-v1", authority=authority, identity=search._storage.identity,
                cost=cost, verification_elapsed_seconds=elapsed,
                remaining_seconds_after_verification=token.seconds - elapsed,
                recovery_authorized=False, reservation_performed=False)


def plan_closed_seeded_descendant(repository, jobs_root, source_id, *, cancellation_token=None):
    """Read-only next-generation cost from a re-proven closed training child.

    No child registration, reservation, checkpoint import or dispatch. This
    evidence cannot substitute for the eventual transaction's ancestry checks.
    """
    from dsnnml.service.tpe_seed_retry_failure import inspect_closed_seeded_training_source

    token = _Deadline(3600, cancellation_token)
    def observe():
        return inspect_closed_seeded_training_source(repository, jobs_root, source_id,
                                                     cancellation_token=token)
    authority = observe()
    token.seconds = authority["remaining_seconds"]
    token.raise_if_requested("seeded_descendant_budget_entry")
    before = repository.get_run_with_order(source_id)
    compiled = prepare_seeded_tpe_order(before["order"], Path(jobs_root) / source_id, source_id)
    compiled["context"].cancellation_token = token
    search = open_seeded_search(compiled)
    def inspect_cost():
        return inspect_seed_replay_cost(search,
            lambda journal, seed: seeded_candidate_context(compiled, journal, seed),
            cancellation_token=token,
            inherited_replay_reserved_epochs=authority["inherited_replay_reserved_epochs"])
    cost = inspect_cost()
    if (cost["search_sha256"] != authority["journal_sha256"]
            or cost["prior_reserved_epochs"] + authority["inherited_replay_reserved_epochs"]
                != authority["reserved_epochs"]
            or observe() != authority or repository.get_run_with_order(source_id) != before
            or seeded_search_identity(compiled) != search._storage.identity or inspect_cost() != cost):
        raise ValueError("seeded descendant authority or cumulative budget changed")
    token.raise_if_requested("seeded_descendant_budget_complete")
    elapsed = token.elapsed()
    return dict(version="seeded-tpe-descendant-plan-v1", authority=authority,
                identity=search._storage.identity, cost=cost, verification_elapsed_seconds=elapsed,
                remaining_seconds_after_verification=token.seconds - elapsed,
                recovery_authorized=False, reservation_performed=False)
