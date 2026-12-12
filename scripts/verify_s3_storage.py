"""Explicit, non-training acceptance against a reviewed versioned TEST bucket.

Writes synthetic bytes only below --prefix; never creates/deletes buckets or
objects. Uses DSNNML_S3_ACCESS_KEY / DSNNML_S3_SECRET_KEY (optional SESSION_TOKEN)
from the process environment. Reports contain no credentials. Not IAM, server
maintenance, multipart or production qualification.
"""

import argparse
import hashlib
import json
import os
from pathlib import Path
from urllib.parse import quote

from dsnnml.service.s3_artifact_store import (
    S3ArtifactStoreError,
    S3RemoteArtifactStore,
    S3StorageProfile,
)


def verify_storage(store, *, prefix, output):
    output = Path(output)
    output.mkdir()  # Refuse overwrite/reuse of an earlier evidence directory.
    source = output / "synthetic.bin"
    payload = b"DSNNML version-pinned S3 acceptance\n"
    source.write_bytes(payload)
    checksum = "sha256:" + hashlib.sha256(payload).hexdigest()
    destination = f"s3://{store.profile.bucket}/{quote(prefix.strip('/') + '/synthetic.bin', safe='/')}"
    checks = []
    report = {"scope": "real_endpoint_synthetic_storage_subset", "status": "failed",
              "profile": store.profile.name, "checks": checks, "production_approved": False,
              "limits": ["No IAM policy qualification, multipart, server restart or remote recovery",
                         "No server version/license/security approval; record service identity separately"]}
    try:
        uri = store.publish_file(source, destination, checksum=checksum)
        checks.append("conditional_put_fixed_version_and_full_readback")
        assert store.publish_file(source, destination, checksum=checksum) == uri
        checks.append("idempotent_publication_no_new_version")
        target = output / "verified.bin"
        store.download_file(uri, target, checksum=checksum, size_bytes=len(payload))
        assert target.read_bytes() == payload
        checks.append("verified_download")
        try:
            store.download_file(uri, output / "corrupt.bin", checksum="sha256:" + "0" * 64, size_bytes=len(payload))
        except S3ArtifactStoreError:
            assert not (output / "corrupt.bin").exists()
            checks.append("wrong_digest_rejected_no_committed_copy")
        else:
            raise AssertionError("wrong digest accepted")
        try:
            store.open_reader(destination)
        except S3ArtifactStoreError:
            checks.append("unpinned_input_refused")
        else:
            raise AssertionError("unpinned input accepted")
        report.update(status="passed", object={"uri": uri, "size_bytes": len(payload), "checksum": checksum})
    finally:
        with (output / "acceptance.json").open("x", encoding="utf-8") as stream:
            json.dump(report, stream, ensure_ascii=False, indent=2)
            stream.write("\n")
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--prefix", required=True)
    args = parser.parse_args()
    config = json.loads(args.profile.read_text(encoding="utf-8"))
    for field in ("read_prefixes", "write_prefixes"):
        config[field] = tuple(config.get(field, []))
    with S3RemoteArtifactStore.connect(
        S3StorageProfile(**config), access_key=os.environ["DSNNML_S3_ACCESS_KEY"],
        secret_key=os.environ["DSNNML_S3_SECRET_KEY"], session_token=os.environ.get("DSNNML_S3_SESSION_TOKEN"),
    ) as store:
        verify_storage(store, prefix=args.prefix, output=args.output.resolve())
    print("Synthetic storage subset passed. See acceptance.json; not production qualification.")


if __name__ == "__main__":
    main()
