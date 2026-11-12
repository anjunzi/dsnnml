"""Read-only supervised-exit evidence and conservative time accounting.

No liveness proof, tensor loading, journal rewrite or recovery authorization.
The caller must supply the original owned node request, not client metadata.
"""

import hashlib
import json
import math
import re
from pathlib import Path

from dsnnml.service.cnn_search_evidence import _regular_file
from dsnnml.service.cnn_search_supervision import validate_terminal_response, validate_tree_observation

RECEIPT_LIMIT = 16 * 1024
JOURNAL_LIMIT = 2 * 1024 * 1024
PHASES = {"recovery_prepared", "trial_importing", "trial_resuming", "trial_running",
          "trial_completed", "selected_delivery", "publishing"}


def _object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("duplicate HPO evidence field")
        result[key] = value
    return result


def _read(path, limit):
    with _regular_file(path).open("rb") as stream:
        data = stream.read(limit + 1)
    if not data or len(data) > limit:
        raise ValueError("HPO exit evidence exceeds byte bounds")
    return data


def _number(value):
    return type(value) in (int, float) and math.isfinite(value) and value >= 0


def inspect_supervised_exit(request, attempt):
    """Verify two identical observations; returned budget is not admission.

    Charge prior cumulative time plus this process's observed upper bound,
    replacing (not adding to) this attempt's last journal observation. Preserve
    all precharged epochs. No refund, elapsed-time reset or source mutation.
    """
    attempt = Path(attempt).absolute()
    try:
        header = json.loads(_read(attempt / 'supervised-exit.json', 32768), object_pairs_hook=_object)
        if isinstance(header, dict) and header.get('schema_version') == '2.0':
            from dsnnml.service.linux_search_evidence import inspect_exit
            return inspect_exit(request, attempt)
    except (OSError, UnicodeError, TypeError, KeyError, RecursionError, OverflowError) as exc:
        raise ValueError('HPO exit evidence is unreadable or invalid') from exc
    expected_root = (request.runtime.local_workspace() / "hpo").absolute()
    if (attempt.parent != expected_root or attempt.resolve(strict=True) != attempt
            or not re.fullmatch(r"[0-9a-f]{32}", attempt.name)):
        raise ValueError("HPO exit evidence is outside the owned attempt")
    envelope = request.envelope
    if envelope.component != "CNNFieldEncoder" or not isinstance(envelope.parameters.get("hpo"), dict):
        raise ValueError("HPO exit evidence requires a CNN search request")

    def observe():
        receipt = _read(attempt / "supervised-exit.json", RECEIPT_LIMIT)
        journal = _read(attempt / "search-state.json", JOURNAL_LIMIT)
        parsed = json.loads(receipt, object_pairs_hook=_object)
        original = (_read(attempt / "supervised-request.json", 8 * 1024 * 1024)
                    if isinstance(parsed, dict) and parsed.get("schema_version") in {"1.1", "1.2", "1.3"} else None)
        response = (_read(attempt / "supervised-response.json", 16 * 1024 * 1024)
                    if isinstance(parsed, dict) and parsed.get("schema_version") == "1.2" else None)
        return receipt, journal, original, response

    try:
        raw_receipt, raw_journal, raw_request, raw_response = observe()
        receipt = json.loads(raw_receipt, object_pairs_hook=_object)
        state = json.loads(raw_journal, object_pairs_hook=_object)
        keys = {"schema_version", "kind", "request_id", "run_id", "node_id", "execution_fingerprint",
                "attempt", "exitcode", "elapsed_seconds_upper_bound", "journal_sha256", "journal_size_bytes",
                "journal_phase", "recovery_authorized", "scope"}
        terminal = isinstance(receipt, dict) and receipt.get("schema_version") == "1.2"
        abrupt_terminal = isinstance(receipt, dict) and receipt.get('schema_version') == '1.3'
        if isinstance(receipt, dict) and receipt.get("schema_version") in {"1.1", "1.2", "1.3"}:
            keys |= {"tree_observation", "request_sha256", "request_size_bytes"}
        if terminal:
            keys |= {"reported_outcome", "response_sha256", "response_size_bytes"}
        if abrupt_terminal:
            keys.add('reported_outcome')
        if not isinstance(receipt, dict) or set(receipt) != keys or not isinstance(state, dict):
            raise ValueError("invalid HPO exit evidence shape")
        identity = dict(run_id=request.runtime.run_id, node_id=envelope.node_id,
                        execution_fingerprint=envelope.execution_fingerprint)
        if (any(receipt.get(k) != v or state.get(k) != v for k, v in identity.items())
                or receipt["request_id"] != request.request_id or receipt["attempt"] != attempt.name
                or receipt["schema_version"] not in {"1.0", "1.1", "1.2", "1.3"} or receipt["kind"] != "cnn_search_supervised_exit"
                or receipt["recovery_authorized"] is not False
                or receipt["scope"] != ("owned_node_process_reported_terminal" if terminal
                                         else 'owned_node_process_terminal_without_response' if abrupt_terminal
                                         else "owned_node_process_exit_without_response")
                or type(receipt["exitcode"]) is not int
                or (receipt["exitcode"] != 0 if terminal else receipt["exitcode"] == 0)):
            raise ValueError("HPO exit receipt identity or scope mismatch")
        if abrupt_terminal and (receipt['reported_outcome'] != 'unreported'
                or request.runtime.device != 'cpu' or envelope.parameters['hpo'].get('workers', 1) != 1
                or state.get('phase') not in {'failed', 'canceled', 'completed'}):
            raise ValueError('HPO abrupt terminal receipt scope differs')
        if raw_request is not None:
            validate_tree_observation(receipt["tree_observation"], receipt["exitcode"], allow_success=terminal)
            if (type(receipt["request_size_bytes"]) is not int or receipt["request_size_bytes"] != len(raw_request)
                    or hashlib.sha256(raw_request).hexdigest() != receipt["request_sha256"]
                    or raw_request != request.to_json().encode("utf-8")):
                raise ValueError("HPO supervised original request differs")
        if terminal:
            outcome = validate_terminal_response(raw_response, request, state.get("phase"))
            if (receipt["reported_outcome"] != outcome or type(receipt["response_size_bytes"]) is not int
                    or receipt["response_size_bytes"] != len(raw_response)
                    or receipt["response_sha256"] != hashlib.sha256(raw_response).hexdigest()):
                raise ValueError("HPO supervised terminal response differs")
        if (type(receipt["journal_size_bytes"]) is not int or receipt["journal_size_bytes"] != len(raw_journal)
                or receipt["journal_sha256"] != hashlib.sha256(raw_journal).hexdigest()
                or receipt["journal_phase"] != state.get("phase")
                or (not terminal and not abrupt_terminal and state.get("phase") not in PHASES)
                or state.get("schema_version") != "1.2" or state.get("kind") != "cnn_search_progress"
                or state.get("parameters") != envelope.parameters
                or state.get("inputs") != {k: ref.to_dict() for k, ref in envelope.inputs.items()}
                or state.get("device") != request.runtime.device
                or state.get("recovery_ready") is not True or state.get("budget_scope") != "direct_retry_lineage"):
            raise ValueError("HPO journal differs from supervised request or recoverable scope")
        prior, observed, total, upper = (state.get("prior_elapsed_seconds"), state.get("elapsed_seconds_observed"),
            state.get("elapsed_seconds_total"), receipt["elapsed_seconds_upper_bound"])
        reserved = state.get("reserved_epochs")
        if (not all(_number(value) for value in (prior, observed, total, upper))
                or total != prior + observed or upper < observed
                or not _number(prior + upper) or type(reserved) is not int or not 0 <= reserved <= 256):
            raise ValueError("HPO supervised cumulative budget is inconsistent")
        if observe() != (raw_receipt, raw_journal, raw_request, raw_response):
            raise ValueError("HPO exit evidence changed during observation")
        return dict(schema_version="1.0", evidence_status="verified", recovery_authorized=False,
            tree_exit_status="observed_empty_owned_job" if raw_request is not None else "not_verified",
            request_id=request.request_id, **identity, attempt=attempt.name,
            receipt_sha256=hashlib.sha256(raw_receipt).hexdigest(), journal_sha256=receipt["journal_sha256"],
            elapsed_seconds_upper_bound=prior + upper, reserved_epochs=reserved,
            **({"reported_outcome": outcome} if terminal else {'reported_outcome': 'unreported'} if abrupt_terminal else {}),
            pending_checks=["source_run_authority", "process_tree_ownership_and_exit",
                            "search_identity", "checkpoint_commit_window", "remaining_budget", "numerical_restore"])
    except (OSError, UnicodeError, TypeError, KeyError, RecursionError, OverflowError) as exc:
        raise ValueError("HPO exit evidence is unreadable or invalid") from exc
