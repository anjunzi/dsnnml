"""Shared version-pinned FieldSurrogate data for preparation and file preview."""

import hashlib
from contextlib import contextmanager

from dsnnml.domain.candidate_assessment import validate_assessment_artifact
from dsnnml.training.field_candidate_data import load_field_candidate_data
from dsnnml.training.field_candidate_identity import MAX_FIELD_BYTES


def _digest(path, check):
    count, digest = 0, hashlib.sha256()
    check("field_candidate_data_hash_open")
    with path.open("rb") as stream:
        while True:
            check("field_candidate_data_hash")
            block = stream.read(1024 * 1024)
            if not block:
                break
            count += len(block)
            if count > MAX_FIELD_BYTES:
                raise ValueError("field candidate file exceeds byte budget")
            digest.update(block)
    check("field_candidate_data_hash_complete")
    return digest.hexdigest()


@contextmanager
def open_field_candidate_data(value, *, sequence_length, stride, condition_variables, field_variables,
                              check=lambda point: None, read_guard=None):
    """Yield immutable arrays after owner metadata, bounded read and byte checks.

    Dataset metadata is an owner assertion, not proof of physical provenance.
    Pin before/after load and after successful use; no download or file writes.
    Parent spatial/weight eligibility must still be established by the caller.
    """
    from dsnnml.inference.storage_scope import require_independent_path

    check("field_candidate_data_metadata")
    if not isinstance(value, dict):
        raise ValueError("field candidate requires an ArtifactRef object")
    try:
        ref = validate_assessment_artifact(value, {"condition_variables": list(condition_variables),
            "field_variables": list(field_variables)}, "FieldSurrogate")
    except ValueError as exc:
        raise ValueError("field candidate requires fixed version/checksum and ordered variable metadata") from exc
    guard = require_independent_path if read_guard is None else read_guard
    path = ref.local_uri_path()
    if path is not None:
        guard(path)
    path = ref.local_path(verify_checksum=False)
    if path is None or not path.is_file() or path.stat().st_size > MAX_FIELD_BYTES:
        raise ValueError("field candidate requires bounded local data")

    def checked(point):
        check(point)
        guard(path)

    expected = ref.checksum[7:].lower()
    if _digest(path, checked) != expected:
        raise ValueError("field candidate checksum mismatch")
    checked("field_candidate_data_read")
    arrays, identity = load_field_candidate_data(path, sequence_length=sequence_length, stride=stride,
        condition_variables=condition_variables, field_variables=field_variables,
        check=lambda: checked("field_candidate_data_read"))
    checked("field_candidate_data_loaded")
    if _digest(path, checked) != expected:
        raise ValueError("field candidate data changed during loading")
    yield ref, arrays, identity
    if _digest(path, checked) != expected:
        raise ValueError("field candidate data changed during use")
