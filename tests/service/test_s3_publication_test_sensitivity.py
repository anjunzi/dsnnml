"""Negative publication fixtures must isolate the guard they claim to test."""

import pytest

from dsnnml.service import s3_publication_config as config
from dsnnml.service import s3_publication_intent as intent
from tests.service import test_s3_publication_config as config_tests
from tests.service import test_s3_publication_intent as intent_tests


def test_wrong_extension_case_detects_missing_extension_guard(tmp_path, monkeypatch):
    def observe_without_extension_gate(**args):
        # Only a test double for the missing guard: a missing file still rejects,
        # so the negative fixture must supply actual bytes to expose the gap.
        try:
            intent._observe(args['source_root'], args['files']['model'], args['config'].profile.max_object_bytes)
        except (OSError, ValueError):
            raise intent.S3PublicationIntentError('synthetic missing source') from None
        return None

    monkeypatch.setattr(intent, 'freeze_publication_intent', observe_without_extension_gate)
    with pytest.raises(pytest.fail.Exception):
        intent_tests.test_freeze_refuses_unsafe_or_unbounded_source_without_modification(tmp_path, 'wrong_extension')


def test_duplicate_configuration_case_detects_missing_duplicate_guard(tmp_path, monkeypatch):
    monkeypatch.setattr(config, '_unique', dict)
    # Use the fixture's actual duplicate-key payload, rather than a better
    # substitute which could leave that original regression test falsely green.
    payload = config_tests.DUPLICATE_CONFIGURATION_BYTES
    with pytest.raises(pytest.fail.Exception):
        config_tests.test_reviewed_digest_does_not_make_invalid_or_oversized_json_valid(tmp_path, payload)
