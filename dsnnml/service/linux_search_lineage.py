"""Unbranched Linux search reservation and full-ancestor budget observations."""
import hashlib
import json
import sqlite3
from contextlib import closing
from pathlib import Path

CLAIM = 'linux_search_retry_claim'


def fingerprint(records, proofs):
    return hashlib.sha256(json.dumps({'records': records, 'proofs': proofs}, sort_keys=True,
                                    ensure_ascii=False, allow_nan=False).encode('utf-8')).hexdigest()


def claim(source, target, digest):
    return dict(contract='linux-serial-search-retry-v1', source_run_id=source,
                attempt_run_id=target, lineage_sha256=digest)


def observe(repository, jobs_root, source_id):
    from dsnnml.service.cnn_search_exit_authority import _inspect_hpo_direct_files
    from dsnnml.service.cnn_search_exit_evidence import _object, _read
    records, proofs, states, seen = [], [], [], set()
    while source_id:
        if source_id in seen or len(records) >= 64:
            raise ValueError('Linux search ancestor cycle or limit')
        seen.add(source_id)
        record = repository.get_run_with_order(source_id)
        proof = _inspect_hpo_direct_files(repository, jobs_root, source_id)
        if (not record or proof['tree_exit_status'] != 'observed_empty_linux_subreaper'
                or records and record['order'] != records[0]['order']):
            raise ValueError('Linux search ancestor order/platform differs')
        path = Path(jobs_root) / source_id / 'hpo' / proof['attempt'] / 'search-state.json'
        raw = _read(path, 2*1024*1024)
        if hashlib.sha256(raw).hexdigest() != proof['journal_sha256']:
            raise ValueError('Linux ancestor journal changed')
        records.append(record)
        proofs.append(proof)
        states.append(json.loads(raw, object_pairs_hook=_object))
        source_id = record['run'].get('source_job_id')
    root_id = records[-1]['run']['job_id']
    for index, record in enumerate(records):
        run = record['run']
        if run.get('root_job_id') != root_id or run.get('attempt') != len(records)-index:
            raise ValueError('Linux search ancestor numbering differs')
        if index + 1 < len(records):
            parent = records[index+1]['run']['job_id']
            expected = claim(parent, run['job_id'], fingerprint(records[index+1:], proofs[index+1:]))
            if (run.get(CLAIM) != expected or states[index].get('resume_source_job_id') != parent
                    or states[index]['prior_elapsed_seconds'] != proofs[index+1]['elapsed_seconds_upper_bound']
                    or states[index]['reserved_epochs'] < states[index+1]['reserved_epochs']):
                raise ValueError('Linux search ancestor budget/claim differs')
        elif CLAIM in run or states[index]['prior_elapsed_seconds'] != 0 or states[index].get('resume_source_job_id'):
            raise ValueError('Linux root search carries ancestor budget')
    if any(repository.get_run_with_order(r['run']['job_id']) != r for r in records):
        raise ValueError('Linux ancestor authority changed')
    return records, proofs


def require_tip(connection, records, child_id=None):
    from dsnnml.service.order_repository import OrderConflictError
    allowed = {r['run']['job_id'] for r in records}
    if child_id is not None:
        allowed.add(child_id)
    rows = connection.execute('SELECT job_id FROM training_runs WHERE order_id = ?',
                              (records[0]['order']['order_id'],)).fetchall()
    if {row[0] for row in rows} != allowed:
        raise OrderConflictError('Linux search must continue its latest generation; branching would reuse budget')


def prepare(repository, jobs_root, source_id):
    records, proofs = observe(repository, jobs_root, source_id)
    with closing(sqlite3.connect(repository.db_path.absolute().as_uri()+'?mode=ro', uri=True)) as connection:
        require_tip(connection, records)
    def recheck():
        if observe(repository, jobs_root, source_id) != (records, proofs):
            raise ValueError('Linux search ancestors changed before reservation')
    return dict(records=records, recheck=recheck,
                linux_search_recovery={'lineage_sha256': fingerprint(records, proofs)})


def check_child(repository, jobs_root, source_id, child_id):
    records, proofs = observe(repository, jobs_root, source_id)
    child = repository.get_run_with_order(child_id)
    if not child or child['run'].get(CLAIM) != claim(source_id, child_id, fingerprint(records, proofs)):
        raise ValueError('Linux search child reservation differs')
    with closing(sqlite3.connect(repository.db_path.absolute().as_uri()+'?mode=ro', uri=True)) as connection:
        require_tip(connection, records, child_id)
    return records, proofs
