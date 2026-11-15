"""Operation-local reuse of read-only delivery proofs, never execution authority.

Every returned proof is fenced by full lineage bytes and current search identity.
Nested reads may borrow a matching-contract guard until its full exit recheck.
No timestamp shortcut, global result cache, persisted token or transaction skip.
"""

import copy
import hashlib
import os
import stat
import threading
from contextvars import ContextVar
from functools import wraps
from pathlib import Path

from dsnnml._paths import io_path, plain_path

_CURRENT = ContextVar("tpe_delivery_audit", default=None)
_MAX_ENTRIES = 8192
_MAX_BYTES = 4 * 1024 ** 3
_NO_SNAPSHOT = object()


class _CacheUnavailable(ValueError):
    """Only the optional directory guard is unavailable, not a valid proof."""


class _CopyFallback(Exception):
    """An evidence value needs Python's full deepcopy protocol."""


def _copy_evidence(value):
    """Copy built-in evidence without generic dispatch at every scalar leaf.

    Preserve exact types and shared references, never JSON-coerce tuples/keys.
    Unknown types and recursive tuples delegate the WHOLE value to deepcopy,
    retaining custom copy protocols and aliasing across the fallback boundary.
    This changes copying cost only; it is not an identity or validation cache.
    """
    memo, pending = {}, object()

    def clone(item):
        kind = type(item)
        if kind in (str, int, float, bool, bytes, type(None)):
            return item
        key = id(item)
        if key in memo:
            if memo[key] is pending:
                raise _CopyFallback()
            return memo[key]
        if kind is dict:
            if any(type(name) is not str for name in item):
                raise _CopyFallback()
            result = {}
            memo[key] = result
            for name, child in item.items():
                result[name] = clone(child)
            return result
        if kind is list:
            result = []
            memo[key] = result
            result.extend(clone(child) for child in item)
            return result
        if kind is tuple:
            memo[key] = pending
            result = tuple(clone(child) for child in item)
            if all(a is b for a, b in zip(item, result)):
                result = item
            memo[key] = result
            return result
        raise _CopyFallback()

    try:
        return clone(value)
    except _CopyFallback:
        return copy.deepcopy(value)


def _check(token):
    if token is not None:
        token.raise_if_requested("tpe_delivery_audit_snapshot")


def audit_scope(function):
    """Share private proofs only through one synchronous read-only operation."""
    @wraps(function)
    def wrapped(*args, **kwargs):
        owner = (os.getpid(), threading.get_ident())
        current = _CURRENT.get()
        if current is not None and current[0] == owner and current[2]["open"]:
            return function(*args, **kwargs)
        proofs = {}
        active = {"open": True, "reuse": True}
        handle = _CURRENT.set((owner, proofs, active))
        try:
            return function(*args, **kwargs)
        finally:
            active["open"] = False
            proofs.clear()
            _CURRENT.reset(handle)
    return wrapped


def _tree(root, token):
    """Hash all names and bytes, including empty directories; reject redirects."""
    pending, records, total = [Path(root).absolute()], [], 0
    while pending:
        _check(token)
        path = pending.pop()
        access = io_path(path)
        if plain_path(access.resolve(strict=True)) != path:
            raise _CacheUnavailable("delivery audit tree is redirected")
        info = access.lstat()
        name = path.relative_to(root).as_posix()
        if len(records) >= _MAX_ENTRIES:
            raise _CacheUnavailable("delivery audit tree exceeds entry limit")
        if stat.S_ISDIR(info.st_mode):
            records.append((name, "directory"))
            with os.scandir(access) as entries:
                for entry in entries:
                    if len(pending) + len(records) >= _MAX_ENTRIES:
                        raise _CacheUnavailable("delivery audit tree exceeds entry limit")
                    pending.append(path / entry.name)
        elif stat.S_ISREG(info.st_mode):
            digest = hashlib.sha256()
            with access.open("rb") as stream:
                while True:
                    _check(token)
                    chunk = stream.read(1024 * 1024)
                    if not chunk:
                        break
                    total += len(chunk)
                    if total > _MAX_BYTES:
                        raise _CacheUnavailable("delivery audit tree exceeds byte limit")
                    digest.update(chunk)
            records.append((name, "file", digest.hexdigest()))
        else:
            raise _CacheUnavailable("delivery audit tree contains a non-regular entry")
    _check(token)
    return tuple(sorted(records))


def _snapshot(repository, jobs_root, child_id, token, *, _multi=False):
    from dsnnml.service.tpe_cnn_execution import tpe_search_identity
    from dsnnml.service.tpe_delivery_authority import (
        capture_delivery_authorities,
        check_delivery_authorities,
    )
    from dsnnml.service.tpe_order_contract import (
        CONTRACT,
        MULTI_CONTRACT,
        prepare_multi_tpe_order,
        prepare_tpe_order,
    )

    root = Path(jobs_root).absolute()
    _check(token)
    current = _CURRENT.get()
    if current is not None:
        for owner, covered_root, snapshot in reversed(current[2].get("coverage", [])):
            if owner is not repository or covered_root != root:
                continue
            authorities, trees, identity = snapshot
            contract = MULTI_CONTRACT if _multi else CONTRACT
            if any(item["run"].get("internal_execution_contract") != contract for item in authorities):
                continue
            ids = [record["run"]["job_id"] for record in authorities]
            if child_id in ids:
                end = ids.index(child_id) + 1
                return _copy_evidence((authorities[:end], trees[:end], identity))
    authorities = capture_delivery_authorities(repository, repository.get_run_with_order(child_id),
                                                cancellation_token=token, _contract=MULTI_CONTRACT if _multi else CONTRACT)
    try:
        trees = tuple((item["run"]["job_id"], _tree(root / item["run"]["job_id"], token))
                      for item in authorities)
    except TimeoutError:
        raise  # Includes the cooperative deadline; never turn it into fallback.
    except OSError as error:
        raise _CacheUnavailable("delivery audit tree cannot be observed") from error
    origin = authorities[0]
    run_id = origin["run"]["job_id"]
    prepared = (prepare_multi_tpe_order if _multi else prepare_tpe_order)(origin["order"], root / run_id, run_id)
    prepared["context"].cancellation_token = token
    identity, _ = tpe_search_identity(prepared["context"], prepared["spec"], prepared["timeout_seconds"],
                                      prepared["max_reserved_epochs"])
    check_delivery_authorities(repository, authorities, cancellation_token=token)
    return authorities, trees, identity


def reuse_delivery_evidence(function):
    """Memoize only this service-created source/child proof with full byte guards."""
    return _reuse_delivery(function, prepared=False)


def reuse_prepared_delivery(function):
    """Reuse read-only imported-checkpoint proof, never an import or a claim."""
    return _reuse_delivery(function, prepared=True)


def reuse_multi_delivery_read(function):
    """Vector source/import reads only; every hit rechecks all bytes and identity."""
    @wraps(function)
    @audit_scope
    def wrapped(repository, jobs_root, source_id, child_id, *, cancellation_token=None):
        key = (function, id(repository), str(Path(jobs_root).absolute()), source_id, child_id, "multi")

        def complete():
            _check(cancellation_token)
            return function(repository, jobs_root, source_id, child_id, cancellation_token=cancellation_token)

        return _reuse_observation(repository, key, complete,
            lambda: _snapshot(repository, jobs_root, child_id, cancellation_token, _multi=True),
            coverage_root=Path(jobs_root).absolute())
    return wrapped


def reuse_multi_training_plan(function):
    """Separate live/historical vector plans under full ancestry/byte guards."""
    @wraps(function)
    @audit_scope
    def wrapped(repository, jobs_root, source_id, child_id, *, cancellation_token=None, _historical=False):
        if type(_historical) is not bool:
            raise ValueError("historical retry planning mode must be boolean")
        key = (function, id(repository), str(Path(jobs_root).absolute()), source_id, child_id, "multi-plan", _historical)

        def complete():
            _check(cancellation_token)
            return function(repository, jobs_root, source_id, child_id,
                            cancellation_token=cancellation_token, _historical=_historical)

        return _reuse_observation(repository, key, complete,
            lambda: _snapshot(repository, jobs_root, child_id, cancellation_token, _multi=True),
            coverage_root=Path(jobs_root).absolute())
    return wrapped


def reuse_closed_retry_source(function):
    """Scalar closed-source reads, with fresh full-byte guards on every hit.

    No covering snapshot is lent to nested scalar readers. Reuse lasts only
    for this synchronous read operation and binds the expected source identity.
    """
    @wraps(function)
    @audit_scope
    def wrapped(repository, workspace, source_id, expected_identity, *, cancellation_token=None):
        root = Path(workspace).absolute()

        def complete():
            _check(cancellation_token)
            return function(repository, workspace, source_id, expected_identity,
                            cancellation_token=cancellation_token)

        if root.name != source_id or not isinstance(expected_identity, str):
            return complete()
        key = (function, id(repository), str(root), source_id, expected_identity, "scalar-closed-retry")
        return _reuse_observation(repository, key, complete,
            lambda: _snapshot(repository, root.parent, source_id, cancellation_token))
    return wrapped


def reuse_multi_preparation_source(function):
    """Guard closed vector preparation reads, binding the caller's expected identity.

    This observes an already closed source, never import, settlement or dispatch.
    An unexpected workspace/identity type falls back to the complete validator.
    """
    @wraps(function)
    @audit_scope
    def wrapped(repository, workspace, source_id, expected_identity, *, cancellation_token=None):
        root = Path(workspace).absolute()

        def complete():
            _check(cancellation_token)
            return function(repository, workspace, source_id, expected_identity,
                            cancellation_token=cancellation_token)

        if root.name != source_id or not isinstance(expected_identity, str):
            return complete()
        key = (function, id(repository), str(root), source_id, expected_identity, "multi-preparation-source")
        return _reuse_observation(repository, key, complete,
            lambda: _snapshot(repository, root.parent, source_id, cancellation_token, _multi=True),
            coverage_root=root.parent)
    return wrapped


def reuse_multi_finalization_read(function):
    """Reuse closed finalization observations, never closure or recovery claims."""
    @wraps(function)
    @audit_scope
    def wrapped(repository, jobs_root, run_id, *, cancellation_token=None):
        key = (function, id(repository), str(Path(jobs_root).absolute()), run_id, "multi-finalization")

        def complete():
            _check(cancellation_token)
            return function(repository, jobs_root, run_id, cancellation_token=cancellation_token)

        return _reuse_observation(repository, key, complete,
            lambda: _snapshot(repository, jobs_root, run_id, cancellation_token, _multi=True),
            coverage_root=Path(jobs_root).absolute())
    return wrapped


def authorities_are_guarded(repository, records):
    """Exact actual ancestry covered until a read-only operation's exit recheck.

    Callers must still poll cancellation/deadlines. No write or claim may use
    this observation as authorization; coverage is removed before exit checks.
    """
    current = _CURRENT.get()
    if (current is None or current[0] != (os.getpid(), threading.get_ident())
            or not current[2]["open"] or not current[2]["reuse"]):
        return False
    return any(owner is repository and snapshot[0] == tuple(records)
               for owner, _, snapshot in current[2].get("coverage", []))


def historical_view_is_guarded(view):
    """Only an explicitly bound reader in this thread's live observation is covered."""
    current = _CURRENT.get()
    return bool(current is not None and current[0] == (os.getpid(), threading.get_ident())
                and current[2]["open"] and current[2]["reuse"]
                and any(item is view for item in current[2].get("historical_views", [])))


def reuse_numerical_observation(key, complete, snapshot, *, cancellation_token=None):
    """Reuse tensors only inside an existing live, fenced read-only inspection.

    The supplied snapshot must re-read checkpoint/data bytes and all execution
    inputs on BOTH sides of every call. This is not an execution authorization;
    the enclosing lineage guard still performs its independent exit recheck.
    No scope is opened here, so ordinary training/import inspections do not
    acquire a cache. Foreign threads and copied, closed contexts cannot borrow it.
    """
    current = _CURRENT.get()
    _check(cancellation_token)
    if (current is None or current[0] != (os.getpid(), threading.get_ident())
            or not current[2]["open"] or not current[2]["reuse"]
            or not current[2].get("coverage")):
        return complete()

    def observe():
        _check(cancellation_token)
        result = snapshot()
        _check(cancellation_token)
        return result

    return _reuse_observation(None, ("numerical-observation", key), complete, observe)


@audit_scope
def observe_historical_view(repository, jobs_root, run_id, view, actual, frozen, operation, *,
                            cancellation_token=None, _multi=True):
    """Fence a read-only historical view with the actual full-byte observation.

    Only the immutable lifecycle overlay differs; trees and search identity are
    shared until the outer actual-state exit check. No guard survives this call.
    """
    root = Path(jobs_root).absolute()
    actual, frozen = _copy_evidence(tuple(actual)), _copy_evidence(tuple(frozen))
    if (not actual or len(actual) != len(frozen)
            or any(a.get("order") != f.get("order") or a["run"].get("job_id") != f["run"].get("job_id")
                   for a, f in zip(actual, frozen))):
        raise ValueError("historical view differs from bound ancestry")

    def snapshot():
        return _snapshot(repository, root, run_id, cancellation_token, _multi=_multi)

    def complete():
        state = _CURRENT.get()[2]
        if not state["reuse"]:
            return operation()
        observed = snapshot()
        if observed[0] != actual:
            raise ValueError("historical view actual authority changed")
        if any(view.get_run_with_order(item["run"]["job_id"]) != item for item in frozen):
            raise ValueError("historical view reader differs from bound records")
        stack = state.setdefault("coverage", [])
        stack.append((view, root, (frozen, observed[1], observed[2])))
        views = state.setdefault("historical_views", [])
        views.append(view)
        try:
            return operation()
        finally:
            views.pop()
            stack.pop()

    return _reuse_observation(repository, ("historical-view", view, operation), complete, snapshot, coverage_root=root)


def _reuse_delivery(function, *, prepared):
    @wraps(function)
    @audit_scope
    def wrapped(repository, jobs_root, source_id, child_id, *, cancellation_token=None, _historical=False, **modes):
        if modes and (not prepared or set(modes) - {"executing", "terminal"}):
            raise TypeError("unsupported delivery proof mode")
        if prepared:
            modes = {"executing": modes.get("executing", False), "terminal": modes.get("terminal", False)}

        def complete():
            _check(cancellation_token)
            return function(repository, jobs_root, source_id, child_id,
                            cancellation_token=cancellation_token, _historical=_historical, **modes)

        key = (function, id(repository), str(Path(jobs_root).absolute()), source_id, child_id,
               _historical, tuple(sorted(modes.items())))
        return _reuse_observation(repository, key, complete,
            lambda: _snapshot(repository, jobs_root, child_id, cancellation_token))
    return wrapped


def reuse_delivery_settlement(function):
    """Reuse a request-bound read-only settlement inspection, never its commit."""
    return _reuse_settlement(function, multi=False)


def reuse_multi_delivery_settlement(function):
    """Vector settlement observations only, guarded by the full multi snapshot."""
    return _reuse_settlement(function, multi=True)


def reuse_multi_delivery_budget(function):
    """Reuse a complete read-only budget proof, bound to its prepared payload."""
    @wraps(function)
    @audit_scope
    def wrapped(repository, request, order, prepared, *, cancellation_token=None):
        from dsnnml.service.tpe_journal import _bytes
        from dsnnml.service.tpe_supervision import _binding

        def arguments():
            root, binding = _binding(request, order, multi=True)
            return root, _bytes(binding), _bytes(order), _bytes(prepared)

        initial = arguments()
        root = initial[0]
        child_id = request.runtime.run_id
        key = (function, id(repository), str(root), initial[1:], "multi-budget")

        def complete():
            _check(cancellation_token)
            return function(repository, request, order, prepared, cancellation_token=cancellation_token)

        def observe():
            if arguments() != initial:
                raise ValueError("delivery audit budget arguments changed")
            result = _snapshot(repository, root.parent, child_id, cancellation_token, _multi=True)
            if arguments() != initial:
                raise ValueError("delivery audit budget arguments changed")
            return result

        return _reuse_observation(repository, key, complete, observe, coverage_root=root.parent)
    return wrapped


def _reuse_settlement(function, *, multi, cover_nested=False):
    @wraps(function)
    @audit_scope
    def wrapped(repository, request, order, *, mode="complete", cancellation_token=None):
        from dsnnml.service.tpe_journal import _bytes
        from dsnnml.service.tpe_supervision import _binding

        def arguments():
            root, binding = _binding(request, order, multi=True) if multi else _binding(request, order)
            return root, _bytes(binding), _bytes(order)

        initial = arguments()
        root = initial[0]
        child_id = request.runtime.run_id
        key = (function, id(repository), str(root), initial[1], initial[2], mode, multi)

        def complete():
            _check(cancellation_token)
            return function(repository, request, order, mode=mode, cancellation_token=cancellation_token)

        def observe():
            if arguments() != initial:
                raise ValueError("delivery audit request or order changed")
            result = (_snapshot(repository, root.parent, child_id, cancellation_token, _multi=True)
                      if multi else _snapshot(repository, root.parent, child_id, cancellation_token))
            if arguments() != initial:
                raise ValueError("delivery audit request or order changed")
            return result

        return _reuse_observation(repository, key, complete, observe,
                                  coverage_root=root.parent if multi or cover_nested else None)
    return wrapped


def reuse_interrupted_export(function):
    """Fence one scalar interrupted-export read, not settlement or closure.

    Repeated ancestor reads borrow this request-bound full-byte observation.
    Coverage ends before its independent exit scan; transaction callers still
    open a fresh inspection before and during each commit. No uncommitted
    artifact approval, multi-objective reader or training policy is changed.
    """
    def inspect(repository, request, order, *, mode="complete", cancellation_token=None):
        return function(repository, request, order, cancellation_token=cancellation_token)

    guarded = _reuse_settlement(inspect, multi=False, cover_nested=True)

    @wraps(function)
    def wrapped(repository, request, order, *, cancellation_token=None):
        return guarded(repository, request, order, cancellation_token=cancellation_token)
    return wrapped


def reuse_committed_export(function):
    """Guard committed export observations; never cache uncommitted recovery."""
    @reuse_delivery_settlement
    def committed(repository, request, order, *, mode="complete", cancellation_token=None):
        return function(repository, request, order, cancellation_token=cancellation_token, _uncommitted=False)

    @wraps(function)
    def wrapped(repository, request, order, *, cancellation_token=None, _uncommitted=False):
        if _uncommitted:
            return function(repository, request, order, cancellation_token=cancellation_token,
                            _uncommitted=_uncommitted)
        return committed(repository, request, order, cancellation_token=cancellation_token)
    return wrapped


def reuse_multi_committed_export(function):
    """Guard only committed vector export reads; no uncommitted entry here."""
    @reuse_multi_delivery_settlement
    def committed(repository, request, order, *, mode="complete", cancellation_token=None):
        return function(repository, request, order, cancellation_token=cancellation_token)

    @wraps(function)
    def wrapped(repository, request, order, *, cancellation_token=None):
        return committed(repository, request, order, cancellation_token=cancellation_token)
    return wrapped


def _reuse_observation(repository, key, complete, snapshot, *, coverage_root=None):
    """Shared optional reuse guard; all callers provide their complete validator."""
    _, proofs, state = _CURRENT.get()

    def observe():
        if not state["reuse"]:
            return _NO_SNAPSHOT
        try:
            return snapshot()
        except _CacheUnavailable:
            # Optional optimization must not impose a new admission limit.
            state["reuse"] = False
            proofs.clear()
            return _NO_SNAPSHOT

    if not state["reuse"]:
        return complete()
    before = observe()
    if before is _NO_SNAPSHOT:
        return complete()
    existing = proofs.get(key)
    if existing is not None:
        if before != existing[1]:
            proofs.clear()
            raise ValueError("delivery audit evidence changed before reuse")
        result = _copy_evidence(existing[2])
    else:
        # Only a real full-lineage snapshot can cover nested readers. The guard is
        # removed BEFORE the exit observation, so the outermost proof must
        # rescan all ancestor bytes and implementation identity before return.
        covered = (coverage_root is not None and isinstance(before, tuple) and len(before) == 3
                   and isinstance(before[0], tuple) and isinstance(before[1], tuple))
        stack = state.setdefault("coverage", [])
        if covered:
            stack.append((repository, coverage_root, before))
        try:
            result = complete()
        except BaseException:
            proofs.clear()
            raise
        finally:
            if covered:
                stack.pop()
    after = observe()
    if after is _NO_SNAPSHOT:
        return complete()  # A previous cached result is never returned here.
    if after != before:
        proofs.clear()
        raise ValueError("delivery audit evidence changed during inspection")
    if existing is None:
        # Retain the repository too: its id cannot be recycled within scope.
        proofs[key] = (repository, _copy_evidence(before), _copy_evidence(result))
    return result
