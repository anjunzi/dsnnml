"""Read-only Linux search proof, identity and conservative settlement checks."""
import json
import math
import re
import sys
from pathlib import Path

from dsnnml.service.linux_search_supervision import CONTRACT, digest, encoded


def inspect_exit(request, attempt):
    from dsnnml.service.cnn_search_exit_evidence import _object, _read, PHASES
    from dsnnml.service.cnn_search_supervision import validate_terminal_response
    from dsnnml.service.pod_process_identity import observe_pod_process

    root = request.runtime.local_workspace().absolute()
    attempt = Path(attempt).absolute()
    directory = root / 'linux-search-supervision'
    if (not sys.platform.startswith('linux') or request.runtime.device != 'cpu'
            or attempt.parent != root / 'hpo' or attempt.resolve(strict=True) != attempt
            or not re.fullmatch('[0-9a-f]{32}', attempt.name)
            or request.envelope.component != 'CNNFieldEncoder'
            or request.envelope.parameters.get('hpo', {}).get('workers', 1) != 1):
        raise ValueError('Linux search proof platform/path differs')

    def observe():
        values = {name: _read(directory / name, limit) for name, limit in (
            ('launch.json', 32768), ('binding.json', 32768), ('settlement.json', 32768), ('request.json', 8*1024*1024))}
        values['receipt'] = _read(attempt / 'supervised-exit.json', 32768)
        values['journal'] = _read(attempt / 'search-state.json', 2*1024*1024)
        values['request'] = _read(attempt / 'supervised-request.json', 8*1024*1024)
        receipt = json.loads(values['receipt'], object_pairs_hook=_object)
        if receipt.get('response_sha256') is not None:
            values['response'] = _read(attempt / 'supervised-response.json', 16*1024*1024)
            values['worker_response'] = _read(directory / 'worker-response.json', 16*1024*1024)
        return values

    raw = observe()
    launch, binding, receipt, state = (json.loads(raw[n], object_pairs_hook=_object)
        for n in ('launch.json', 'binding.json', 'receipt', 'journal'))
    if any(type(v) is not dict for v in (launch, binding, receipt, state)):
        raise ValueError('Linux search evidence shape invalid')
    if (set(launch) != {'contract', 'nonce', 'request_sha256', 'owner', 'started_ns', 'deadline_ns',
                       'prior_elapsed_seconds', 'order_sha256', 'run_id'}
            or set(binding) != {'contract', 'launch_sha256', 'guardian', 'worker'}
            or set(receipt) != {'schema_version', 'kind', 'contract', 'scope', 'request_id', 'run_id',
                'node_id', 'execution_fingerprint', 'attempt', 'exitcode', 'recovery_authorized',
                'journal_sha256', 'journal_size_bytes', 'journal_phase', 'request_sha256', 'launch_sha256',
                'binding_sha256', 'stopped_ns', 'reason', 'elapsed_seconds_upper_bound', 'reported_outcome',
                'response_sha256', 'tree_observation'}):
        raise ValueError('Linux search evidence fields invalid')
    if (any(v['contract'] != CONTRACT for v in (launch, binding, receipt))
            or receipt['schema_version'] != '2.0' or receipt['kind'] != 'cnn_search_supervised_exit'
            or receipt['scope'] != 'owned_linux_serial_search' or receipt['recovery_authorized'] is not False
            or raw['receipt'] != raw['settlement.json']
            or raw['request'] != raw['request.json'] or raw['request'] != request.to_json().encode('utf-8')
            or launch['request_sha256'] != digest(raw['request']) or receipt['request_sha256'] != launch['request_sha256']
            or receipt['launch_sha256'] != digest(raw['launch.json']) or binding['launch_sha256'] != receipt['launch_sha256']
            or receipt['binding_sha256'] != digest(raw['binding.json'])
            or type(launch['nonce']) is not str or not re.fullmatch('[0-9a-f]{32}', launch['nonce'])
            or launch['run_id'] != request.runtime.run_id
            or receipt['request_id'] != request.request_id or receipt['attempt'] != attempt.name
            or type(receipt['exitcode']) is not int
            or receipt['reason'] not in {'completed', 'owner_lost', 'owner_cancel', 'owner_timeout', 'deadline', 'supervisor_signal'}):
        raise ValueError('Linux search launch/settlement binding differs')
    from dsnnml.service.order_repository import ReadOnlyRunRepository
    record = ReadOnlyRunRepository(root.parent / 'control_plane.sqlite3').get_run_with_order(request.runtime.run_id)
    if not record or launch['order_sha256'] != digest(encoded(record['order'])):
        raise ValueError('Linux search launch order differs')
    tree = receipt['tree_observation']
    if (type(tree) is not dict or set(tree) != {'backend', 'guardian_pid', 'worker_pid', 'active_processes', 'reaped_processes'}
            or tree['backend'] != 'linux_subreaper' or type(tree['active_processes']) is not int or tree['active_processes'] != 0
            or type(tree['reaped_processes']) is not int or not 1 <= tree['reaped_processes'] <= 4096):
        raise ValueError('Linux owned descendant exit unproven')
    identities = [launch['owner'], binding['guardian'], binding['worker']]
    states = []
    for identity in identities:
        if type(identity) is not dict or set(identity) != {'identity', 'sha256'}:
            raise ValueError('Linux search process identity missing')
        states.append(observe_pod_process(identity['identity'], expected_sha256=identity['sha256'])['status'])
    if (states[1:] != ['stopped', 'stopped'] or states[0] == 'unknown'
            or receipt['reason'] == 'owner_lost' and states[0] != 'stopped'
            or len({v['identity']['pid'] for v in identities}) != 3
            or any(v['identity']['scope'] != identities[0]['identity']['scope'] for v in identities)
            or tree['guardian_pid'] != binding['guardian']['identity']['pid']
            or tree['worker_pid'] != binding['worker']['identity']['pid']):
        raise ValueError('Linux owned process identity/stop differs')
    identity = dict(run_id=request.runtime.run_id, node_id=request.envelope.node_id,
                    execution_fingerprint=request.envelope.execution_fingerprint)
    if (any(receipt[k] != v or state.get(k) != v for k, v in identity.items())
            or state.get('schema_version') != '1.2' or state.get('kind') != 'cnn_search_progress'
            or state.get('parameters') != request.envelope.parameters
            or state.get('inputs') != {k: v.to_dict() for k, v in request.envelope.inputs.items()}
            or state.get('device') != 'cpu' or state.get('recovery_ready') is not True
            or state.get('budget_scope') != 'direct_retry_lineage'
            or state.get('phase') not in PHASES | {'failed', 'canceled', 'completed'}
            or receipt['journal_phase'] != state.get('phase')
            or receipt['journal_sha256'] != digest(raw['journal'])
            or type(receipt['journal_size_bytes']) is not int or receipt['journal_size_bytes'] != len(raw['journal'])):
        raise ValueError('Linux search journal differs')
    prior, observed, total, upper = (state.get('prior_elapsed_seconds'), state.get('elapsed_seconds_observed'),
                                    state.get('elapsed_seconds_total'), receipt['elapsed_seconds_upper_bound'])
    if (any(type(v) not in (int, float) or not math.isfinite(v) or v < 0
            for v in (prior, observed, total, upper, launch['prior_elapsed_seconds']))
            or total != prior + observed or upper < observed or launch['prior_elapsed_seconds'] != prior
            or any(type(v) is not int or v <= 0 for v in (launch['started_ns'], launch['deadline_ns'], receipt['stopped_ns']))
            or receipt['stopped_ns'] < launch['started_ns']
            or upper != (receipt['stopped_ns']-launch['started_ns']) / 1000000000
            or launch['deadline_ns'] != launch['started_ns'] + int((request.envelope.parameters['hpo']['timeout_seconds']-prior)*1000000000)
            or type(state.get('reserved_epochs')) is not int or not 0 <= state['reserved_epochs'] <= 256):
        raise ValueError('Linux search cumulative settlement inconsistent')
    outcome = receipt['reported_outcome']
    if outcome == 'unreported':
        if receipt['exitcode'] == 0 or receipt['response_sha256'] is not None:
            raise ValueError('Linux unreported exit inconsistent')
    else:
        if (receipt['exitcode'] != 0 or raw.get('response') != raw.get('worker_response')
                or receipt['response_sha256'] != digest(raw.get('response', b''))):
            raise ValueError('Linux terminal response differs')
        if outcome == 'canceled':
            response = json.loads(raw['response'], object_pairs_hook=_object)
            if response.get('status') != outcome or response.get('request_id') != request.request_id or state['phase'] != 'canceled':
                raise ValueError('Linux canceled response differs')
        elif validate_terminal_response(raw['response'], request, state['phase']) != outcome:
            raise ValueError('Linux outcome differs')
    if observe() != raw:
        raise ValueError('Linux search evidence changed during observation')
    return dict(schema_version='1.0', evidence_status='verified', recovery_authorized=False,
        tree_exit_status='observed_empty_linux_subreaper', request_id=request.request_id, **identity,
        attempt=attempt.name, receipt_sha256=digest(raw['receipt']), journal_sha256=digest(raw['journal']),
        elapsed_seconds_upper_bound=prior+upper, reserved_epochs=state['reserved_epochs'],
        reported_outcome=outcome, exitcode=receipt['exitcode'], stop_reason=receipt['reason'],
        pending_checks=['source_run_authority', 'search_identity', 'checkpoint_commit_window', 'remaining_budget', 'numerical_restore'])
