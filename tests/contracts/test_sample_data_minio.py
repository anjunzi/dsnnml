"""Sample mirror verifies versions and refuses overwrite or local changes."""

import io
import json

import boto3
import pytest
from botocore.stub import Stubber

from scripts.sync_sample_data_minio import BUCKET, PREFIX, inventory, mirror


@pytest.fixture
def pack(tmp_path):
    (tmp_path / "sample_catalog.json").write_text(json.dumps({"training_executed": False}), encoding="utf-8")
    return tmp_path


@pytest.mark.parametrize("corrupt", [False, True])
def test_existing_version_is_verified_without_overwrite(pack, corrupt):
    rows, snapshot = inventory(pack)
    key = PREFIX + snapshot + "/sample_catalog.json"
    payload = b"bad" if corrupt else (pack / "sample_catalog.json").read_bytes()
    client = boto3.client("s3", region_name="us-east-1", aws_access_key_id="test", aws_secret_access_key="test")
    with Stubber(client) as stub:
        stub.add_response("head_object", {"VersionId": "fixed"}, {"Bucket": BUCKET, "Key": key})
        stub.add_response("get_object", {"Body": io.BytesIO(payload), "ContentLength": len(payload)},
            {"Bucket": BUCKET, "Key": key, "VersionId": "fixed"})
        if corrupt:
            with pytest.raises(ValueError, match="refusing overwrite"):
                mirror(client, pack, rows, snapshot, publish=True)
        else:
            result = mirror(client, pack, rows, snapshot, publish=True)
            assert result[0]["version_id"] == "fixed" and result[0]["uploaded"] is False
        stub.assert_no_pending_responses()


def test_missing_object_published_then_read_by_version(pack):
    rows, snapshot = inventory(pack)
    entry = rows[0]
    key = PREFIX + snapshot + "/sample_catalog.json"
    payload = (pack / entry["path"]).read_bytes()
    client = boto3.client("s3", region_name="us-east-1", aws_access_key_id="test", aws_secret_access_key="test")
    with Stubber(client) as stub:
        stub.add_client_error("head_object", service_error_code="404", http_status_code=404,
            expected_params={"Bucket": BUCKET, "Key": key})
        stub.add_response("put_object", {"VersionId": "new"}, {"Bucket": BUCKET, "Key": key,
            "Body": payload, "Metadata": {"sha256": entry["sha256"], "scope": "synthetic-sample-mirror"}})
        stub.add_response("get_object", {"Body": io.BytesIO(payload), "ContentLength": len(payload)},
            {"Bucket": BUCKET, "Key": key, "VersionId": "new"})
        assert mirror(client, pack, rows, snapshot, publish=True)[0]["uploaded"] is True
        stub.assert_no_pending_responses()


def test_private_file_refused(pack):
    (pack / ".env").write_text("synthetic")
    with pytest.raises(ValueError, match="private"):
        inventory(pack)


def test_local_change_refused_before_network(pack):
    rows, snapshot = inventory(pack)
    (pack / "sample_catalog.json").write_text("changed")
    with pytest.raises(ValueError, match="changed before"):
        mirror(None, pack, rows, snapshot, publish=True)
