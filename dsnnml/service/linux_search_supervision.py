"""Owned Linux serial-search guardian; persisted observations are not permits.

Only server-created requests enter this path. A fresh private subreaper owns
the numerical child, survives loss of its caller long enough to reap descendants,
and never treats a dead PID or a journal phase as proof of an empty tree.
"""
import hashlib
import json
import multiprocessing
import os
from pathlib import Path
import signal
import sys
import time
import uuid

CONTRACT = 'linux-serial-search-supervision-v1'


def applies(request):
    return (sys.platform.startswith('linux') and request.runtime.device == 'cpu'
        and request.envelope.component == 'CNNFieldEncoder'
        and isinstance(request.envelope.parameters.get('hpo'), dict)
        and request.envelope.parameters['hpo'].get('workers', 1) == 1
        and request.runtime.metadata.get('defer_cnn_checkpoint_cleanup') is True)


def digest(raw):
    return hashlib.sha256(raw).hexdigest()


def write_once(path, raw):
    with path.open('xb') as stream:
        stream.write(raw)
        stream.flush()
        os.fsync(stream.fileno())
    directory = os.open(str(path.parent), os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(directory)
    finally:
        os.close(directory)


def encoded(value):
    return json.dumps(value, sort_keys=True, ensure_ascii=False, allow_nan=False).encode('utf-8')


def _owner_stop(lifeline):
    try:
        message = lifeline.recv_bytes(32)
    except EOFError:
        return 'owner_lost'
    if message not in (b'owner_cancel', b'owner_timeout'):
        raise ValueError('invalid owned search stop message')
    return message.decode('ascii')


def _attempt(root):
    attempts = []
    for path in (root / 'hpo').iterdir():
        attempts.append(path)
        if len(attempts) > 1:
            raise ValueError('Linux search attempt ambiguous')
    if len(attempts) != 1:
        raise ValueError('Linux search attempt missing')
    return attempts[0]


def _authority(request):
    from dsnnml.service.order_repository import ReadOnlyRunRepository
    root = request.runtime.local_workspace().absolute()
    record = ReadOnlyRunRepository(root.parent / 'control_plane.sqlite3').get_run_with_order(request.runtime.run_id)
    if (not record or root.name != request.runtime.run_id or root.resolve() != root
            or record['run'].get('status') != 'running' or record['run'].get('device') != 'cpu'
            or record['run'].get('internal_execution_contract')
            or record['order'].get('requested_delivery_format') != 'onnx'
            or len(record['order']['recipe_snapshot']['nodes']) != 1
            or request.runtime.metadata.get('resume_source_run_id', '') != record['run'].get('source_job_id', '')
            or record['order']['recipe_snapshot']['nodes'][0]['parameters'] != request.envelope.parameters):
        raise ValueError('Linux search requires a running owned standalone CPU/ONNX Run')
    return record


def begin(request):
    from dsnnml.service.pod_process_identity import capture_pod_process
    record = _authority(request)
    root = request.runtime.local_workspace().absolute()
    prior = 0.
    if record['run'].get('source_job_id'):
        from dsnnml.service.cnn_search_exit_authority import inspect_hpo_recovery_files
        from dsnnml.service.order_repository import ReadOnlyRunRepository
        from dsnnml.service.linux_search_lineage import check_child
        check_child(ReadOnlyRunRepository(root.parent / 'control_plane.sqlite3'), root.parent,
                    record['run']['source_job_id'], request.runtime.run_id)
        evidence = inspect_hpo_recovery_files(ReadOnlyRunRepository(root.parent / 'control_plane.sqlite3'),
                                             root.parent, record['run']['source_job_id'])
        prior = evidence['elapsed_seconds_upper_bound']
    seconds = request.envelope.parameters['hpo']['timeout_seconds'] - prior
    if seconds <= 0 or (root / 'hpo').exists():
        raise ValueError('Linux search budget exhausted or attempt already exists')
    directory = root / 'linux-search-supervision'
    directory.mkdir()  # A failed/incomplete intent cannot be reused or backfilled.
    raw = request.to_json().encode('utf-8')
    write_once(directory / 'request.json', raw)
    started = time.monotonic_ns()
    launch = dict(contract=CONTRACT, nonce=uuid.uuid4().hex, request_sha256=digest(raw),
        owner=capture_pod_process(os.getpid()), started_ns=started,
        deadline_ns=started + int(seconds * 1000000000), prior_elapsed_seconds=prior,
        order_sha256=digest(encoded(record['order'])), run_id=request.runtime.run_id)
    write_once(directory / 'launch.json', encoded(launch))
    return directory, launch


def guardian(registry, request_json, cancel_event, lifeline, directory, launch):
    """Spawn-only, single reaper. No host signal policy or subreaper changes."""
    from dsnnml.service._linux_preview_guardian import _arm, _stop_owned_children
    from dsnnml.service.node_runner import NodeExecutionRequest
    from dsnnml.service.node_worker import _node_worker_entry
    from dsnnml.service.pod_process_identity import capture_pod_process
    from dsnnml.service.process_tree import isolate_current_process_group

    directory = Path(directory)
    request = NodeExecutionRequest.from_json(request_json)
    isolate_current_process_group()
    _arm()  # Reuse only the owned-child primitive, never preview reports.
    if (os.getppid() != launch['owner']['identity']['pid']
            or (directory / 'launch.json').read_bytes() != encoded(launch)):
        raise ValueError('Linux search owner/launch changed before spawn')
    _authority(request)
    context = multiprocessing.get_context('spawn')
    start_event = context.Event()
    response = directory / 'worker-response.json'
    worker = context.Process(target=_node_worker_entry,
        args=(registry, request_json, cancel_event, start_event, str(response), os.getpid(), True),
        name='dsnnml-linux-search-worker', daemon=False)
    halted = []
    signal.signal(signal.SIGTERM, lambda *_: halted.append(True))
    signal.signal(signal.SIGINT, lambda *_: halted.append(True))
    reaped = {}
    cleaned = False
    reason = 'completed'
    try:
        if time.monotonic_ns() >= launch['deadline_ns']:
            raise TimeoutError('Linux search deadline expired before spawn')
        worker.start()
        binding = dict(contract=CONTRACT, launch_sha256=digest(encoded(launch)),
            guardian=capture_pod_process(os.getpid()), worker=capture_pod_process(worker.pid))
        write_once(directory / 'binding.json', encoded(binding))
        if lifeline.poll():
            reason = _owner_stop(lifeline)
        else:
            start_event.set()  # Both identities are durable before numerical work.
            while True:
                if halted:
                    reason = 'supervisor_signal'
                    break
                if time.monotonic_ns() >= launch['deadline_ns']:
                    reason = 'deadline'
                    break
                if lifeline.poll(.01):
                    reason = _owner_stop(lifeline)
                    break
                if os.waitid(os.P_PID, worker.pid, os.WEXITED | os.WNOHANG | os.WNOWAIT) is not None:
                    # Multiprocessing owns the direct child's wait; the private
                    # subreaper owns all other adopted descendants.
                    worker.join()
                    reaped[worker.pid] = worker.exitcode
                    if cancel_event.is_set():
                        reason = 'owner_cancel'
                    break
        _stop_owned_children(reaped)
        cleaned = True
        if worker.pid not in reaped:
            raise ValueError('Linux search direct child exit not observed')
        exitcode = reaped[worker.pid]
        # If cleanup reaped the numerical child, tell its multiprocessing handle
        # that the owner already consumed the wait status (no second wait).
        worker._popen.returncode = exitcode
        _seal(request, directory, launch, binding, reason, exitcode, len(reaped))
    finally:
        if worker.pid is not None and not cleaned:
            _stop_owned_children(reaped)
        if worker.pid in reaped:
            worker._popen.returncode = reaped[worker.pid]
            worker.close()
        lifeline.close()


def _seal(request, directory, launch, binding, reason, exitcode, count):
    from dsnnml.service.cnn_search_exit_evidence import _object, _read
    from dsnnml.service.cnn_search_supervision import validate_terminal_response
    attempt = _attempt(request.runtime.local_workspace())
    raw_state = _read(attempt / 'search-state.json', 2 * 1024 * 1024)
    state = json.loads(raw_state, object_pairs_hook=_object)
    raw_response = None
    outcome = 'unreported'
    if exitcode == 0:
        raw_response = _read(directory / 'worker-response.json', 16 * 1024 * 1024)
        response = json.loads(raw_response, object_pairs_hook=_object)
        if response.get('status') == 'canceled' and state.get('phase') == 'canceled' and response.get('request_id') == request.request_id:
            outcome = 'canceled'
        else:
            outcome = validate_terminal_response(raw_response, request, state.get('phase'))
    stopped = time.monotonic_ns()
    receipt = dict(schema_version='2.0', kind='cnn_search_supervised_exit', contract=CONTRACT,
        scope='owned_linux_serial_search', request_id=request.request_id, run_id=request.runtime.run_id,
        node_id=request.envelope.node_id, execution_fingerprint=request.envelope.execution_fingerprint,
        attempt=attempt.name, exitcode=exitcode, recovery_authorized=False,
        journal_sha256=digest(raw_state), journal_size_bytes=len(raw_state), journal_phase=state.get('phase'),
        request_sha256=digest(request.to_json().encode('utf-8')), launch_sha256=digest(encoded(launch)),
        binding_sha256=digest(encoded(binding)), stopped_ns=stopped, reason=reason,
        elapsed_seconds_upper_bound=(stopped-launch['started_ns']) / 1000000000,
        reported_outcome=outcome, response_sha256=digest(raw_response) if raw_response is not None else None,
        tree_observation=dict(backend='linux_subreaper', guardian_pid=os.getpid(), worker_pid=binding['worker']['identity']['pid'],
                              active_processes=0, reaped_processes=count))
    raw = encoded(receipt)
    write_once(directory / 'settlement.json', raw)
    write_once(attempt / 'supervised-request.json', request.to_json().encode('utf-8'))
    if raw_response is not None:
        write_once(attempt / 'supervised-response.json', raw_response)
    write_once(attempt / 'supervised-exit.json', raw)


def execute(executor, registry, request, observer, cancellation_token):
    from dsnnml.domain.cancellation import CancellationRequested
    from dsnnml.service.node_runner import NodeExecutionError, NodeExecutionResult
    from dsnnml.service.node_worker import NodeWorkerError
    context = executor._context(request, cancellation_token)
    process = None
    writer = reader = None
    started_observer = False
    try:
        if cancellation_token is not None:
            cancellation_token.raise_if_requested('before_linux_search')
        if observer is not None:
            observer.started(context)
            started_observer = True
        directory, launch = begin(request)
        mp = multiprocessing.get_context('spawn')
        cancel_event = mp.Event()
        reader, writer = mp.Pipe(duplex=False)
        process = mp.Process(target=guardian,
            args=(registry, request.to_json(), cancel_event, reader, str(directory), launch),
            name='dsnnml-linux-search-guardian', daemon=False)
        process.start()
        reader.close()
        cancel_started = None
        while process.is_alive():
            now = time.monotonic()
            if cancellation_token is not None and cancellation_token.is_requested:
                cancel_event.set()
                cancel_started = cancel_started or now
                if now-cancel_started >= executor.cancel_grace_seconds and not writer.closed:
                    writer.send_bytes(b'owner_cancel')
                    writer.close()
            if (executor.timeout_seconds is not None and
                    now-launch['started_ns']/1000000000 >= executor.timeout_seconds and not writer.closed):
                writer.send_bytes(b'owner_timeout')
                writer.close()
            if time.monotonic_ns() > launch['deadline_ns'] + 3000000000:
                raise NodeWorkerError('Linux search guardian stop unproven')
            process.join(timeout=.05)
        process.join()
        if process.exitcode != 0:
            raise NodeWorkerError('Linux search supervisor failed; stop/settlement unproven')
        from dsnnml.service.linux_search_evidence import inspect_exit
        evidence = inspect_exit(request, _attempt(request.runtime.local_workspace()))
        if cancellation_token is not None:
            cancellation_token.raise_if_requested('linux_search_stopped')
        if evidence['reported_outcome'] == 'unreported':
            raise NodeWorkerError('node worker exited without a response (exitcode=%s)' % evidence['exitcode'])
        from dsnnml.service.cnn_search_exit_evidence import _object, _read
        response = json.loads(_read(directory / 'worker-response.json', 16*1024*1024), object_pairs_hook=_object)
        if response['status'] == 'canceled':
            raise CancellationRequested(response.get('reason', ''), response.get('safe_point', 'linux_search'))
        if response['status'] != 'succeeded':
            raise NodeWorkerError(response.get('error') or 'Linux search failed')
        result = NodeExecutionResult.from_transport_dict(response['result'])
        if observer is not None:
            observer.succeeded(context, result)
        return result
    except Exception as exc:
        if observer is not None and started_observer:
            observer.failed(context, exc)
        if isinstance(exc, (CancellationRequested, NodeExecutionError)):
            raise
        raise NodeExecutionError(context, exc) from exc
    finally:
        if writer is not None:
            writer.close()
        if reader is not None:
            reader.close()
        if process is not None and process.pid is not None:
            process.join(timeout=2.5)
            if process.is_alive():
                # Last-resort stop is not a successful descendant observation.
                process.kill()
                process.join(timeout=.5)
            if not process.is_alive():
                process.close()
