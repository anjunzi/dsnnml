"""Read a version-pinned same-grid trajectory without fitting or window expansion."""

import hashlib
from contextlib import contextmanager

from dsnnml.domain.temporal_graph import DATA_PARAMETERS
from dsnnml.domain.temporal_incremental import validate_temporal_candidate_artifact
from dsnnml.training.temporal_candidate_identity import temporal_candidate_fingerprint
from dsnnml.training.temporal_field_data import MAX_TEMPORAL_BYTES, load_temporal_field


def _digest(path, check):
    size, digest = 0, hashlib.sha256()
    check("temporal_candidate_data_hash_open")
    with path.open("rb") as stream:
        while True:
            check("temporal_candidate_data_hash")
            block = stream.read(1024 * 1024)
            if not block:
                break
            size += len(block)
            if size > MAX_TEMPORAL_BYTES:
                raise ValueError("temporal candidate file exceeds byte budget")
            digest.update(block)
    check("temporal_candidate_data_hash_complete")
    return digest.hexdigest()


@contextmanager
def open_temporal_candidate_data(value, parameters, *, check=lambda point: None, read_guard=None):
    """Yield pinned ref, readonly canonical arrays and actual window fingerprints.

    Metadata is asserted by the data owner, not independent physical evidence.
    Byte/window bounds are not hard RSS limits. Preview process isolation remains
    required. No extraction, downloads, rewriting or fitting is performed here.
    """
    from dsnnml.inference.storage_scope import require_independent_path

    if not isinstance(parameters, dict) or set(parameters) - DATA_PARAMETERS:
        raise ValueError("temporal candidate requires resolved temporal data parameters")
    ref = validate_temporal_candidate_artifact(value, parameters)
    if "sequence_length" not in parameters:
        raise ValueError("temporal candidate requires sequence_length")
    guard = read_guard or require_independent_path
    path = ref.local_uri_path()
    if path is not None:
        guard(path)
    path = ref.local_path(verify_checksum=False)
    if (path is None or not path.is_file() or path.suffix.lower() != ".npz"
            or path.stat().st_size > MAX_TEMPORAL_BYTES):
        raise ValueError("temporal candidate requires a bounded local NPZ")

    def checked(point):
        check(point)
        guard(path)

    expected = ref.checksum[7:].lower()
    if _digest(path, checked) != expected:
        raise ValueError("temporal candidate data checksum mismatch")
    checked("temporal_candidate_data_read")
    data = load_temporal_field(path, **parameters, check=lambda: checked("temporal_candidate_data_read"))
    checked("temporal_candidate_data_loaded")
    fingerprint = temporal_candidate_fingerprint(data, check=lambda: checked("temporal_candidate_data_fingerprint"))
    if _digest(path, checked) != expected:
        raise ValueError("temporal candidate data changed during loading")
    yield ref, data, fingerprint
    if _digest(path, checked) != expected:
        raise ValueError("temporal candidate data changed during use")
