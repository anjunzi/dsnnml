"""Queued HTTP retries revalidate after admission, not only before enqueueing."""

import sys

import pytest

from tests.service.installed_publication_queue_acceptance import verify_file


@pytest.mark.skipif(sys.platform != 'linux', reason='qualified Linux CPU HTTP; WIN01 remains separate')
@pytest.mark.parametrize('fault', ['file', 'parent'])
def test_queued_publication_source_change_closes_failed_without_upload_or_training(tmp_path, fault):
    report = verify_file(tmp_path / fault, fault=fault)
    assert report['status'] == 'passed'
    assert report['queued_public']['status'] == 'pending'
    assert report['terminal_public']['status'] == 'failed'
    assert report['retry_epochs'] == 0
    assert report['no_new_source_get_or_put'] is True
