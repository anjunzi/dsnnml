"""Bootstrap and verify ONLY the explicitly owned loopback MinIO test instance.

Creates one new versioned synthetic bucket and scoped temporary STS sessions.
Tests that scoped credentials cannot delete a newly created synthetic version;
does not clean up objects, volumes or containers. Never prints credential values.
"""

import argparse
import hashlib
import json
import re
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from pathlib import Path
from urllib.parse import urlsplit

import boto3
from botocore.config import Config
from botocore.exceptions import ClientError

from dsnnml.service.s3_artifact_store import (
    S3ArtifactStoreError,
    S3RemoteArtifactStore,
    S3StorageProfile,
    object_uri,
)
from scripts.verify_s3_storage import verify_storage


def verify(config_root, output, *, bucket_name=None):
    output.mkdir()
    raw = json.loads((config_root / "profile.json").read_text(encoding="utf-8"))
    if bucket_name is not None:
        raw["bucket"] = bucket_name
    # Validate before reading root secrets or constructing privileged clients.
    for field in ("read_prefixes", "write_prefixes"):
        raw[field] = tuple(raw[field])
    profile = S3StorageProfile(**raw)
    if (urlsplit(raw["endpoint_url"]).hostname != "127.0.0.1"
            or re.fullmatch(r"dsnnml-acceptance-20261123(?:-[a-z0-9]+)?", raw["bucket"]) is None):
        raise ValueError("only the owned loopback synthetic sandbox is allowed")
    common = dict(endpoint_url=profile.endpoint_url, region_name=profile.region, verify=profile.ca_bundle or True,
                  config=Config(signature_version="s3v4", connect_timeout=3, read_timeout=5,
                                retries={"total_max_attempts": 1}, proxies={},
                                s3={"addressing_style": "path"}, request_checksum_calculation="when_required",
                                response_checksum_validation="when_required"))
    root_creds = dict(aws_access_key_id=(config_root / "secrets/root-user").read_text(encoding="ascii"),
                      aws_secret_access_key=(config_root / "secrets/root-password").read_text(encoding="ascii"))
    s3 = boto3.client("s3", **root_creds, **common)
    sts = boto3.client("sts", **root_creds, **common)
    checks = []
    report = {"scope": "real_minio_community_loopback_synthetic_subset", "status": "failed",
              "bucket": raw["bucket"], "checks": checks, "production_approved": False,
              "direct_s3_http_input": False}
    try:
        deadline = time.monotonic() + 45
        while True:
            try:
                existing = s3.list_buckets()["Buckets"]
                break
            except Exception:
                if time.monotonic() >= deadline:
                    raise RuntimeError("owned MinIO test instance did not become ready") from None
                time.sleep(.5)
        bucket = raw["bucket"]
        if any(item["Name"] == bucket for item in existing):
            raise ValueError("test bucket already exists; do not overwrite a previous acceptance")
        s3.create_bucket(Bucket=bucket)
        s3.put_bucket_versioning(Bucket=bucket, VersioningConfiguration={"Status": "Enabled"})
        assert s3.get_bucket_versioning(Bucket=bucket)["Status"] == "Enabled"
        checks.append("new_owned_bucket_versioning_enabled")
        initial = s3.put_object(Bucket=bucket, Key="acceptance/versions.bin", Body=b"old")
        newest = s3.put_object(Bucket=bucket, Key="acceptance/versions.bin", Body=b"new")
        assert initial["VersionId"] != newest["VersionId"]

        def scoped(actions, name):
            policy = {"Version": "2012-10-17", "Statement": [{"Effect": "Allow", "Action": actions,
                       "Resource": [f"arn:aws:s3:::{bucket}/acceptance/*"]}]}
            result = sts.assume_role(RoleArn="arn:aws:iam::000000000000:role/dsnnml-test",
                                     RoleSessionName=name, DurationSeconds=3600, Policy=json.dumps(policy))
            return result["Credentials"]

        writer = scoped(["s3:GetObject", "s3:GetObjectVersion", "s3:PutObject"], "dsnnml-writer")
        reader = scoped(["s3:GetObjectVersion"], "dsnnml-reader")
        for name, credential in (("writer", writer), ("reader", reader)):
            safe = {key: credential[key] for key in ("AccessKeyId", "SecretAccessKey", "SessionToken")}
            secret_path = config_root / "secrets" / f"{bucket}-{name}.json"
            with secret_path.open("x", encoding="utf-8") as stream:
                json.dump(safe, stream)
            secret_path.chmod(0o600)
        checks.append("scoped_temporary_sts_sessions_created")
        (output / "algorithm-profile.json").write_text(json.dumps(raw, indent=2), encoding="utf-8")
        with S3RemoteArtifactStore.connect(profile, access_key=writer["AccessKeyId"],
                secret_key=writer["SecretAccessKey"], session_token=writer["SessionToken"]) as store:
            old_uri = object_uri(bucket, "acceptance/versions.bin", initial["VersionId"])
            store.download_file(old_uri, output / "old.bin", checksum="sha256:" + hashlib.sha256(b"old").hexdigest(), size_bytes=3)
            assert (output / "old.bin").read_bytes() == b"old"
            checks.append("old_version_preserved_after_new_version")
            verify_storage(store, prefix="acceptance/sdk", output=output / "sdk")
            checks.append("native_adapter_real_storage_subset")
            concurrent_key = "acceptance/concurrent.bin"
            concurrent_uri = f"s3://{bucket}/{concurrent_key}"
            digest = "sha256:" + hashlib.sha256(b"old").hexdigest()
            with ThreadPoolExecutor(max_workers=2) as pool:
                calls = [pool.submit(store.publish_file, output / "old.bin", concurrent_uri, checksum=digest) for _ in range(2)]
                receipts = [call.result(timeout=30) for call in calls]
            assert receipts[0] == receipts[1]
            versions = s3.list_object_versions(Bucket=bucket, Prefix=concurrent_key).get("Versions", [])
            assert len([v for v in versions if v["Key"] == concurrent_key]) == 1
            checks.append("two_same_object_writers_one_version")
            different = output / "different.bin"
            different.write_bytes(b"new")
            try:
                store.publish_file(different, concurrent_uri, checksum="sha256:" + hashlib.sha256(b"new").hexdigest())
            except S3ArtifactStoreError:
                checks.append("conflicting_bytes_refused_without_overwrite")
            else:
                raise AssertionError("different bytes were published under an occupied key")
            missing = object_uri(bucket, "acceptance/versions.bin", "00000000-0000-0000-0000-000000000001")
            try:
                store.open_reader(missing)
            except S3ArtifactStoreError:
                checks.append("missing_fixed_version_refused")
            else:
                raise AssertionError("missing version unexpectedly readable")
        with closing(boto3.client("s3", **common, aws_access_key_id=writer["AccessKeyId"],
                          aws_secret_access_key=writer["SecretAccessKey"], aws_session_token=writer["SessionToken"])) as restricted:
            for action in (lambda: restricted.put_object(Bucket=bucket, Key="outside/forbidden.bin", Body=b"no"),
                           lambda: restricted.delete_object(Bucket=bucket, Key="acceptance/versions.bin", VersionId=initial["VersionId"])):
                try:
                    action()
                except ClientError as exc:
                    assert exc.response["ResponseMetadata"]["HTTPStatusCode"] == 403
                else:
                    raise AssertionError("scoped writer performed a forbidden action")
            checks.append("server_denies_outside_prefix_and_version_delete")
        with S3RemoteArtifactStore.connect(profile, access_key=reader["AccessKeyId"],
                secret_key=reader["SecretAccessKey"], session_token=reader["SessionToken"]) as read_store:
            with read_store.open_reader(old_uri) as body:
                assert body.read() == b"old"
            try:
                read_store.publish_file(output / "old.bin", f"s3://{bucket}/acceptance/reader-forbidden.bin",
                                       checksum="sha256:" + hashlib.sha256(b"old").hexdigest())
            except S3ArtifactStoreError:
                checks.append("server_enforces_read_only_session")
            else:
                raise AssertionError("read-only session published an object")
        with S3RemoteArtifactStore.connect(profile, access_key=writer["AccessKeyId"],
                secret_key="wrong-synthetic-secret", session_token=writer["SessionToken"]) as wrong:
            try:
                wrong.open_reader(old_uri)
            except S3ArtifactStoreError:
                checks.append("real_server_rejects_wrong_signature")
            else:
                raise AssertionError("wrong signature was accepted")
        report.update(status="passed", original_version_uri=old_uri, bucket=bucket,
                      limits=["Community is unmaintained; local synthetic test only", "No production qualification",
                              "Restart/concurrency and algorithm HTTP acceptance recorded separately"])
    finally:
        s3.close()
        sts.close()
        with (output / "acceptance.json").open("x", encoding="utf-8") as stream:
            json.dump(report, stream, ensure_ascii=False, indent=2)
            stream.write("\n")
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--bucket", help="A new owned test bucket with the fixed dsnnml-acceptance-20261123 prefix")
    args = parser.parse_args()
    result = verify(args.config.resolve(), args.output.resolve(), bucket_name=args.bucket)
    print(json.dumps({"status": result["status"], "checks": result["checks"]}, ensure_ascii=False))


if __name__ == "__main__":
    main()
