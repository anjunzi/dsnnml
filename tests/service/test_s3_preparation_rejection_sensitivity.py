"""A queued preparation rejection must fail for its intended reason."""

import pytest

from tests.service import test_s3_preparation_retry as retry


@pytest.mark.parametrize("fault", ["model", "ancestor", "canceled", "output-denied"])
def test_queued_rejection_does_not_accept_unrelated_failure(tmp_path, monkeypatch, fault):
    def unrelated_failure(repository, *, expected, config, store):
        if fault == "output-denied":
            # Persist a real invocation/exception but never reach the SDK PUT.
            # The old assertion mistakes this unrelated failure for denial.
            with repository.publication_execution(expected=expected, config=config, store=store):
                raise RuntimeError("unrelated synthetic pre-upload error")
        raise ValueError("unrelated synthetic pre-dispatch error")

    monkeypatch.setattr(retry, "publish", unrelated_failure)
    with pytest.raises((AssertionError, pytest.fail.Exception)):
        retry.test_queued_preparation_retry_rechecks_before_upload(tmp_path, fault)


def test_queued_denial_requires_actual_put_attempt(tmp_path, monkeypatch):
    def mimic_denial_without_put(repository, *, expected, config, store):
        with repository.publication_execution(expected=expected, config=config, store=store):
            raise RuntimeError("S3 conditional publication failed")

    monkeypatch.setattr(retry, "publish", mimic_denial_without_put)
    with pytest.raises((AssertionError, pytest.fail.Exception)):
        retry.test_queued_preparation_retry_rechecks_before_upload(tmp_path, "output-denied")
