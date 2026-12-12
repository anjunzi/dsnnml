"""Real POSIX filesystem rejection; run explicitly on existing Python3.8 Linux."""

import os

import pytest

from tests.service.test_s3_publication_intent import prepared

pytestmark = pytest.mark.skipif(os.name != "posix", reason="POSIX filesystem contract")


@pytest.mark.parametrize("kind", ["file_link", "parent_link", "root_link", "fifo"])
def test_publication_refuses_linked_and_nonregular_local_sources(tmp_path, kind):
    from dsnnml.service.s3_publication_intent import (
        S3PublicationIntentError,
        freeze_publication_intent,
    )

    source, args = prepared(tmp_path)
    if kind == "file_link":
        (source / "linked.onnx").symlink_to(source / "step.onnx")
        args["files"]["model"] = "linked.onnx"
    elif kind == "parent_link":
        other = tmp_path / "other"
        other.mkdir()
        (other / "step.onnx").write_bytes(b"abc")
        (source / "nested").symlink_to(other, target_is_directory=True)
        args["files"]["model"] = "nested/step.onnx"
    elif kind == "root_link":
        link = tmp_path / "linked-root"
        link.symlink_to(source, target_is_directory=True)
        args["source_root"] = link
    else:
        os.mkfifo(str(source / "pipe.onnx"))
        args["files"]["model"] = "pipe.onnx"
    with pytest.raises(S3PublicationIntentError):
        freeze_publication_intent(**args)
    assert (source / "step.onnx").read_bytes() == b"abc"
    assert (source / "card.json").read_bytes() == b"{}"
