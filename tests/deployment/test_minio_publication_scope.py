"""Maintainer acceptance guard: unsafe scopes fail before Docker or S3 use."""

import pytest


@pytest.mark.parametrize("prefix", ["acceptance/", "old/", "acceptance/output-../", "acceptance/output-a/../b/", "https://example.invalid/", "acceptance/output-a"])
def test_real_publication_requires_new_bounded_synthetic_prefix(tmp_path, prefix):
    from scripts.verify_minio_publication import verify

    with pytest.raises(ValueError, match="synthetic output prefix"):
        verify(config_root=tmp_path / "not-present", output=tmp_path / "report",
               prefix=prefix, expected_image="sha256:" + "0" * 64)
    assert not (tmp_path / "report").exists()
