"""Mirror a prepared synthetic sample pack to the owned local MinIO sandbox.

Default is read-only verification. --publish adds missing content-addressed
objects, never overwrites mismatches or deletes historical evidence. No training.
"""
import argparse
import hashlib
import json
from contextlib import closing
from pathlib import Path
from urllib.parse import quote

import boto3
from botocore.config import Config
from botocore.exceptions import ClientError

from dsnnml._paths import is_relative_to
from scripts.verify_minio_restart import inspect_owned

# Existing synthetic acceptance bucket; never target a business bucket.
BUCKET = "dsnnml-acceptance-20261123-b"
PREFIX = "acceptance/sample-data/"
LIMIT = 64 * 1024 * 1024


def inventory(root):
    root = Path(root).absolute()
    if root.resolve(strict=True) != root or not (root / "sample_catalog.json").is_file():
        raise ValueError("Use a prepared sample pack, not arbitrary directories")
    catalog = json.loads((root / "sample_catalog.json").read_text("utf-8"))
    if catalog.get("training_executed") is not False:
        raise ValueError("Pack must declare no training executed")
    rows, total = [], 0
    for path in sorted(root.rglob("*")):
        if path.is_symlink() or path.resolve() != path.absolute():
            raise ValueError("Redirected sample path")
        if not path.is_file():
            continue
        relative = path.relative_to(root).as_posix()
        if any(part.startswith(".") or part.lower() in {"secrets", "credentials", "__pycache__"}
               for part in path.relative_to(root).parts):
            raise ValueError("Hidden or private file in sample pack")
        size = path.stat().st_size
        if size > LIMIT:
            raise ValueError("Sample file exceeds size limit")
        total += size
        if total > 256 * 1024 * 1024 or len(rows) >= 2000:
            raise ValueError("Sample pack exceeds bounded mirror scope")
        payload = path.read_bytes()
        if len(payload) != size:
            raise ValueError("Sample changed during inventory")
        rows.append(dict(path=relative, size_bytes=size, sha256=hashlib.sha256(payload).hexdigest()))
    encoded = json.dumps(rows, sort_keys=True, separators=(",", ":")).encode()
    return rows, hashlib.sha256(encoded).hexdigest()


def mirror(client, root, rows, snapshot, *, publish=False):
    results = []
    for entry in rows:
        key = PREFIX + snapshot + "/" + entry["path"]
        payload = (root / entry["path"]).read_bytes()
        if len(payload) != entry["size_bytes"] or hashlib.sha256(payload).hexdigest() != entry["sha256"]:
            raise ValueError("Local sample changed before synchronization")
        uploaded = False
        try:
            head = client.head_object(Bucket=BUCKET, Key=key)
            version = head.get("VersionId")
        except ClientError as error:
            if error.response["Error"]["Code"] not in {"404", "NoSuchKey", "NotFound"} or not publish:
                raise
            version = client.put_object(Bucket=BUCKET, Key=key, Body=payload,
                Metadata={"sha256": entry["sha256"], "scope": "synthetic-sample-mirror"}).get("VersionId")
            uploaded = True
        if not version or version == "null":
            raise ValueError("Object version required")
        response = client.get_object(Bucket=BUCKET, Key=key, VersionId=version)
        with closing(response["Body"]) as stream:
            actual = stream.read(entry["size_bytes"] + 1)
        if (response["ContentLength"] != entry["size_bytes"] or len(actual) != entry["size_bytes"]
                or hashlib.sha256(actual).hexdigest() != entry["sha256"]):
            raise ValueError("Remote mismatch; refusing overwrite")
        results.append({**entry, "version_id": version, "uploaded": uploaded,
            "uri": f"s3://{BUCKET}/{quote(key, safe='/')}?versionId={quote(version, safe='')}"})
    if inventory(root) != (rows, snapshot):
        raise ValueError("Local pack changed during synchronization")
    return results


def synchronize(source, config_root, expected_image, report_path, *, publish=False):
    source, config_root, report_path = map(lambda p: Path(p).absolute(), (source, config_root, report_path))
    if report_path.exists() or is_relative_to(report_path, source):
        raise ValueError("Report must be a new file outside the source pack")
    rows, snapshot = inventory(source)
    observed = inspect_owned(expected_image)
    if observed["status"] != "running" or observed["ports"].get("9000/tcp") != [{"HostIp": "127.0.0.1", "HostPort": "19443"}]:
        raise ValueError("Only the owned running loopback sandbox is permitted")
    profile = json.loads((config_root / "profile.json").read_text("utf-8"))
    if profile["endpoint_url"] != "https://127.0.0.1:19443":
        raise ValueError("Not the approved local test endpoint")
    common = dict(endpoint_url=profile["endpoint_url"], region_name="us-east-1", verify=profile["ca_bundle"],
        config=Config(signature_version="s3v4", proxies={}, connect_timeout=3, read_timeout=10,
            retries={"total_max_attempts": 1}, s3={"addressing_style": "path"},
            request_checksum_calculation="when_required", response_checksum_validation="when_required"))
    credentials = dict(aws_access_key_id=(config_root / "secrets/root-user").read_text("ascii"),
                       aws_secret_access_key=(config_root / "secrets/root-password").read_text("ascii"))
    report = dict(schema_version="sample-minio-mirror-v1", status="failed", source=str(source),
        snapshot_sha256=snapshot, bucket=BUCKET, prefix=PREFIX + snapshot + "/", training_executed=False,
        production_approved=False, algorithm_s3_admission_granted=False, mode="publish" if publish else "check")
    report_path.parent.mkdir(parents=True, exist_ok=True)
    try:
        with closing(boto3.client("s3", **common, **credentials)) as owner, closing(
                boto3.client("sts", **common, **credentials)) as sts:
            if owner.get_bucket_versioning(Bucket=BUCKET).get("Status") != "Enabled":
                raise ValueError("Existing test bucket must have versioning enabled")
            actions = ["s3:GetObject", "s3:GetObjectVersion"] + (["s3:PutObject"] if publish else [])
            policy = {"Version": "2012-10-17", "Statement": [{"Effect": "Allow", "Action": actions,
                "Resource": [f"arn:aws:s3:::{BUCKET}/{PREFIX}{snapshot}/*"]}]}
            session = sts.assume_role(RoleArn="arn:aws:iam::000000000000:role/dsnnml-test",
                RoleSessionName="sample-mirror", DurationSeconds=3600, Policy=json.dumps(policy))["Credentials"]
        with closing(boto3.client("s3", **common, aws_access_key_id=session["AccessKeyId"],
                aws_secret_access_key=session["SecretAccessKey"], aws_session_token=session["SessionToken"])) as client:
            report["files"] = mirror(client, source, rows, snapshot, publish=publish)
        report.update(status="passed", file_count=len(rows), total_bytes=sum(row["size_bytes"] for row in rows),
                      uploaded_count=sum(row["uploaded"] for row in report["files"]))
    finally:
        with report_path.open("x", encoding="utf-8") as stream:
            json.dump(report, stream, ensure_ascii=False, indent=2)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("source-pack", "config-root", "expected-image", "report"):
        parser.add_argument("--" + name, required=True)
    parser.add_argument("--publish", action="store_true")
    args = parser.parse_args()
    try:
        result = synchronize(args.source_pack, args.config_root, args.expected_image, args.report, publish=args.publish)
    except Exception:
        parser.exit(2, "Sample mirror failed; retained local/remote evidence. No overwrite/delete or credential output.\n")
    print(json.dumps({key: result[key] for key in ("status", "snapshot_sha256", "file_count", "total_bytes", "uploaded_count")}))


if __name__ == "__main__":
    main()
