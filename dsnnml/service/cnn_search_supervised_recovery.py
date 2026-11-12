"""Worker-only authorization of an owned direct HPO retry, never client flags."""

import hashlib
import json

from dsnnml.service.cnn_search_exit_authority import inspect_hpo_recovery_files
from dsnnml.service.cnn_search_exit_evidence import _object, _read
from dsnnml.service.order_repository import ReadOnlyRunRepository


def authorize_supervised_recovery(context, source_state):
    """Bind the active child Run and source evidence before any import/update."""
    runtime = context.runtime
    root = runtime.local_workspace().absolute()
    source_id = runtime.metadata.get("resume_source_run_id")
    if (runtime.device != "cpu" or runtime.metadata.get("executor") != "node_process"
            or not source_id or source_id == runtime.run_id or root.name != runtime.run_id):
        raise ValueError("supervised HPO recovery requires an owned CPU node retry")
    database = root.parent / "control_plane.sqlite3"
    if not database.is_file():
        raise ValueError("supervised HPO recovery requires existing service authority")
    repository = ReadOnlyRunRepository(database)

    def observe_child():
        child = repository.get_run_with_order(runtime.run_id)
        source = repository.get_run_with_order(source_id)
        if not child or not source:
            raise ValueError("supervised HPO source/child authority missing")
        run, parent = child["run"], source["run"]
        if (run.get("status") != "running" or run.get("device") != "cpu"
                or run.get("job_id") != runtime.run_id or run.get("source_job_id") != source_id
                or run.get("internal_execution_contract") or parent.get("status") != "failed"
                or child["order"] != source["order"] or run.get("order_id") != child["order"].get("order_id")
                or run.get("delivery_options") != child["order"].get("delivery_options")
                or run.get("root_job_id") != parent.get("root_job_id")
                or type(run.get("attempt")) is not int or type(parent.get("attempt")) is not int
                or run["attempt"] != parent["attempt"] + 1):
            raise ValueError("supervised HPO retry does not retain direct source order/lineage")
        if json.loads(_read(root / "order.json", 8 * 1024 * 1024), object_pairs_hook=_object) != child["order"]:
            raise ValueError("supervised HPO retry disk order differs")
        status = json.loads(_read(root / "status.json", 8 * 1024 * 1024), object_pairs_hook=_object)
        keys = ("job_id", "order_id", "status", "device", "source_job_id", "root_job_id", "attempt", "delivery_options")
        if any(status.get(k) != run.get(k) for k in keys):
            raise ValueError("supervised HPO retry disk Run differs")
        return child, source

    original = observe_child()
    evidence = inspect_hpo_recovery_files(repository, root.parent, source_id)
    if evidence['tree_exit_status'] == 'observed_empty_linux_subreaper':
        from dsnnml.service.linux_search_lineage import check_child
        check_child(repository, root.parent, source_id, runtime.run_id)
    attempt = root.parent / source_id / "hpo" / evidence["attempt"]
    journal_bytes = _read(attempt / "search-state.json", 2 * 1024 * 1024)
    request = json.loads(_read(attempt / "supervised-request.json", 8 * 1024 * 1024), object_pairs_hook=_object)
    if (hashlib.sha256(journal_bytes).hexdigest() != evidence["journal_sha256"]
            or json.loads(journal_bytes, object_pairs_hook=_object) != source_state
            or context.envelope is None or context.envelope.to_dict() != request["envelope"]):
        raise ValueError("supervised HPO source journal/envelope changed")

    def recheck():
        if evidence['tree_exit_status'] == 'observed_empty_linux_subreaper':
            check_child(repository, root.parent, source_id, runtime.run_id)
        if (observe_child() != original
                or inspect_hpo_recovery_files(repository, root.parent, source_id) != evidence):
            raise ValueError("supervised HPO authority changed during recovery")

    recheck()
    return evidence, recheck
