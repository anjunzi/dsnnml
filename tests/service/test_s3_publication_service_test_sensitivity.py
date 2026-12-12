"""Output-entry negative tests must not accept unrelated parser failures."""

from types import SimpleNamespace

import pytest

from tests.service import test_s3_publication_service as entry


@pytest.mark.parametrize("fault", ["unpaired", "public_host", "process", "missing_credentials"])
def test_output_entry_rejects_unrelated_usage_error(tmp_path, monkeypatch, fault):
    # No child is launched. The old broad assertion accepts both usage text and
    # an unrelated S3_OUTPUT error as proof of the intended startup gate.
    monkeypatch.setattr(entry.subprocess, "run", lambda *args, **kwargs: SimpleNamespace(
        returncode=2, stderr=b"usage: serve --s3-output-config FILE\nserve: error: S3_OUTPUT unrelated synthetic rejection\n",
    ))
    with pytest.raises(AssertionError):
        entry.test_serve_output_configuration_fails_closed_before_task_creation(tmp_path, fault)
