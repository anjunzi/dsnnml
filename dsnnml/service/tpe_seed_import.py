"""Pinned cross-Run seeded checkpoint/journal import, never a retry grant."""

import json

from dsnnml._paths import io_path, plain_path
from dsnnml.service.tpe_checkpoint_import import import_tpe_checkpoint
from dsnnml.service.tpe_journal import MAX_BYTES, _bytes, _object
from dsnnml.service.tpe_seed_replay_cost import inspect_seed_replay_cost
from dsnnml.service.tpe_seed_retry_plan import open_seeded_search, seeded_candidate_context


def import_seeded_search(source_compiled, target_compiled, *, expected_cost, cancellation_token=None,
                         inherited_replay_reserved_epochs=0):
    """Copy exact committed chains and pinned numerical checkpoints once.

    Callers must separately prove stopped authority, consume preparation and
    reserve replay cost. Historical ledgers are copied without refund/reset;
    partial failures leave a non-reusable target for owning lifecycle inspection.
    """
    def check():
        if cancellation_token is not None:
            cancellation_token.raise_if_requested("seeded_search_import")

    check()
    source, target = open_seeded_search(source_compiled), open_seeded_search(target_compiled)
    source_root = source_compiled["context"].runtime.local_workspace().absolute()
    target_root = target_compiled["context"].runtime.local_workspace().absolute()
    if (source._storage.identity != target._storage.identity or source_root == target_root
            or source_root in target_root.parents or target_root in source_root.parents
            or source_compiled["context"].runtime.run_id == target_compiled["context"].runtime.run_id):
        raise ValueError("seed import requires distinct same-contract Runs")
    def source_context(journal, seed):
        return seeded_candidate_context(source_compiled, journal, seed)
    def target_context(journal, seed):
        context = seeded_candidate_context(target_compiled, journal, seed)
        context.cancellation_token = cancellation_token
        return context
    def cost(search, context):
        return inspect_seed_replay_cost(search, context, cancellation_token=cancellation_token,
            inherited_replay_reserved_epochs=inherited_replay_reserved_epochs)
    before = cost(source, source_context)
    if _bytes(before) != _bytes(expected_cost):
        raise ValueError("seed import source differs from pinned numerical plan")
    snapshot = source.read()
    target._storage._owned_path()
    attempt = target._storage.directory.parent
    check()
    io_path(attempt).mkdir(exist_ok=False)

    def copy_chain(old, new, revision):
        new._owned_path()
        io_path(new.directory).mkdir(exist_ok=False)
        for index in range(revision + 1):
            check()
            path = old.directory / f"{index:04d}.json"
            if plain_path(io_path(path).resolve(strict=True)) != plain_path(path.absolute()) or not io_path(path).is_file():
                raise ValueError("seed import journal path changed")
            with io_path(path).open("rb") as stream:
                raw = stream.read(MAX_BYTES + 1)
            if len(raw) > MAX_BYTES:
                raise ValueError("seed import journal exceeds byte bound")
            value = json.loads(raw, object_pairs_hook=_object)
            if _bytes(value) != raw:
                raise ValueError("seed import journal is not canonical")
            new._publish(value)

    prior, imports = 0, []
    history = snapshot["state"]["history"]
    for index, event in enumerate(history):
        check()
        if event["kind"] not in {"pending", "completed"}:
            continue
        pending = {**event, "kind": "pending", "value": None}
        prefix = [*history[:index], pending]
        old, new = source._candidate(prefix, prior), target._candidate(prefix, prior)
        if not io_path(old._storage.directory).exists():
            continue
        state = old.read()
        new._storage._owned_path()
        io_path(new._storage.directory.parent).mkdir(exist_ok=False)
        for item in before["seeds"]:
            if item["number"] != event["number"]:
                continue
            seed = item["seed"]
            workspace = new._storage.directory.parent / f"seed-{seed:010d}" / f"trial-{event['number'] + 1:03d}"
            io_path(workspace).mkdir(parents=True, exist_ok=False)
            check()
            result = import_tpe_checkpoint(old.seed_identity, pending, source_context(old, seed),
                                           target_context(new, seed), expected=item["checkpoint"])
            imports.append({"number": event["number"], "seed": seed, **result})
        copy_chain(old._storage, new._storage, state["state"]["revision"])
        if new.verify(lambda seed: target_context(new, seed)) != state or old.read() != state:
            raise ValueError("seed candidate import differs from pinned source")
        prior = state["reserved_epochs"]
    copy_chain(source._storage, target._storage, snapshot["state"]["revision"])
    if (target.verify(target_context) != snapshot or source.read() != snapshot
            or cost(source, source_context) != before or cost(target, target_context) != before):
        raise ValueError("seed search import changed numerical evidence or budget")
    check()
    return dict(version="seeded-tpe-import-v1", identity=source._storage.identity,
                source_run_id=source_compiled["context"].runtime.run_id,
                target_run_id=target_compiled["context"].runtime.run_id,
                search_sha256=snapshot["sha256"], imports=imports,
                historical_reserved_epochs=snapshot["reserved_epochs"],
                import_verified=True, recovery_authorized=False)
