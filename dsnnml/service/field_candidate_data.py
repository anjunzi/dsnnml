"""Shared version-pinned FieldSurrogate data for preparation and file preview."""

import hashlib
from contextlib import contextmanager

from dsnnml.domain.candidate_assessment import validate_assessment_artifact
from dsnnml.training.field_candidate_data import load_field_candidate_data
from dsnnml.training.field_candidate_identity import MAX_FIELD_BYTES


def _digest(path, check):
    count, digest = 0, hashlib.sha256()
    with path.open("rb") as stream:
        while True:
            check("field_candidate_data_hash")
            block = stream.read(1024 * 1024)
            if not block:
                return digest.hexdigest()
            count += len(block)
            if count > MAX_FIELD_BYTES:
                raise ValueError("field candidate file exceeds byte budget")
            digest.update(block)


@contextmanager
def open_field_candidate_data(value, *, sequence_length, stride, condition_variables, field_variables,
                              check=lambda point: None):
    """Yield immutable arrays after owner metadata, bounded read and byte checks.

    Dataset metadata is an owner assertion, not proof of physical provenance.
    Pin before/after load and after successful use; no download or file writes.
    Parent spatial/weight eligibility must still be established by the caller.
    """
    check("field_candidate_data_metadata")
    if not isinstance(value, dict):
        raise ValueError("field candidate requires an ArtifactRef object")
    try:
        ref = validate_assessment_artifact(value, {"condition_variables": list(condition_variables),
            "field_variables": list(field_variables)}, "FieldSurrogate")
    except ValueError as exc:
        raise ValueError("field candidate requires fixed version/checksum and ordered variable metadata") from exc
    path = ref.local_path(verify_checksum=False)
    if path is None or not path.is_file() or path.stat().st_size > MAX_FIELD_BYTES:
        raise ValueError("field candidate requires bounded local data")
    expected = ref.checksum[7:].lower()
    if _digest(path, check) != expected:
        raise ValueError("field candidate checksum mismatch")
    arrays, identity = load_field_candidate_data(path, sequence_length=sequence_length, stride=stride,
        condition_variables=condition_variables, field_variables=field_variables,
        check=lambda: check("field_candidate_data_read"))
    if _digest(path, check) != expected:
        raise ValueError("field candidate data changed during loading")
    yield ref, arrays, identity
    if _digest(path, check) != expected:
        raise ValueError("field candidate data changed during use")
