"""Version-pinned FieldSurrogate candidate inputs, internal preparation only."""

import hashlib
import re
from contextlib import contextmanager

from dsnnml.domain.artifacts import ArtifactRef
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
    if not isinstance(value, dict):
        raise ValueError("field candidate requires an ArtifactRef object")
    ref = ArtifactRef.from_value(value)
    metadata = ref.metadata
    if (ref.kind != "dataset" or ref.format != "npz" or not isinstance(ref.checksum, str)
            or re.fullmatch(r"sha256:[0-9a-fA-F]{64}", ref.checksum) is None
            or metadata.get("contract_id") != "temporal-field-surrogate-v1"
            or not isinstance(metadata.get("dataset_version"), str) or not metadata["dataset_version"]
            or metadata["dataset_version"].strip() != metadata["dataset_version"]
            or metadata.get("condition_variables") != list(condition_variables)
            or metadata.get("field_variables") != list(field_variables)):
        raise ValueError("field candidate requires fixed version/checksum and ordered variable metadata")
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
