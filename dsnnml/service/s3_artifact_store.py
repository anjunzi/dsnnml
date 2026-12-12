"""Version-pinned S3 transport. No order mutation, model loading or recovery grant.

The caller is a trusted service/Worker, not an end user's request. Profiles and
credentials are supplied by its maintainer. Ordinary HTTP orders remain local.
"""

from __future__ import annotations

import base64
import hashlib
import json
import math
import os
import re
import tempfile
import time
import typing as _typing
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import parse_qs, quote, unquote, urlsplit


class S3ArtifactStoreError(RuntimeError):
    """Stable, credential-free failure; never expose SDK response/URL text."""


def _version(value):
    if not isinstance(value, str) or not value.strip() or value == "null" or len(value) > 1024:
        raise S3ArtifactStoreError("S3 requires a fixed non-null object version")
    if any(ord(c) < 32 or ord(c) == 127 for c in value):
        raise S3ArtifactStoreError("invalid S3 object version")
    return value


def object_uri(bucket: str, key: str, version_id: str) -> str:
    """Encode key/version once; key is never used as a local path."""
    return f"s3://{bucket}/{quote(key, safe='/')}?versionId={quote(_version(version_id), safe='')}"


@dataclass(frozen=True)
class S3StorageProfile:
    name: str
    endpoint_url: str
    bucket: str
    read_prefixes: _typing.Tuple[str, ...]
    write_prefixes: _typing.Tuple[str, ...] = ()
    region: str = "us-east-1"
    ca_bundle: _typing.Union[str, None] = None
    max_object_bytes: int = 64 * 1024 * 1024
    max_publication_bytes: int = 256 * 1024 * 1024
    transfer_timeout_seconds: float = 60.0

    def __post_init__(self):
        endpoint = urlsplit(self.endpoint_url)
        if (endpoint.scheme != "https" or not endpoint.hostname or endpoint.username
                or endpoint.password or endpoint.query or endpoint.fragment
                or endpoint.path not in ("", "/")):
            raise ValueError("S3 endpoint must be a credential-free HTTPS origin")
        if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]{0,63}", self.name):
            raise ValueError("invalid S3 profile name")
        if not re.fullmatch(r"[a-z0-9][a-z0-9.-]{1,61}[a-z0-9]", self.bucket):
            raise ValueError("invalid S3 bucket")
        if type(self.max_object_bytes) is not int or not 0 < self.max_object_bytes <= 5 * 1024**3:
            raise ValueError("S3 max_object_bytes must be in 1..5 GiB (single PUT only)")
        if type(self.max_publication_bytes) is not int or self.max_publication_bytes < 1:
            raise ValueError("S3 max_publication_bytes must be positive")
        if (type(self.transfer_timeout_seconds) not in (int, float)
                or not math.isfinite(self.transfer_timeout_seconds) or not 0 < self.transfer_timeout_seconds <= 600):
            raise ValueError("S3 transfer_timeout_seconds must be finite in (0, 600]")
        if not isinstance(self.region, str) or not re.fullmatch(r"[a-z0-9-]{1,64}", self.region):
            raise ValueError("invalid S3 region")
        if self.ca_bundle is not None and (not isinstance(self.ca_bundle, str) or not Path(self.ca_bundle).is_file()):
            raise ValueError("S3 CA must be an existing file or None for system trust")
        for prefixes in (self.read_prefixes, self.write_prefixes):
            if not isinstance(prefixes, tuple) or any(
                not isinstance(p, str) or not p or not p.endswith("/")
                or any(ord(c) < 32 or ord(c) == 127 for c in p) for p in prefixes
            ):
                raise ValueError("S3 permissions require explicit slash-terminated prefix tuples")


class S3RemoteArtifactStore:
    """S3 implementation of the remote artifact transport seam.

    Injecting a client is reserved for service construction/tests, never HTTP
    requests. It must be configured for the profile endpoint and bounded I/O.
    """

    def __init__(self, profile: S3StorageProfile, *, client):
        self.profile = profile
        self._client = client

    @classmethod
    def connect(cls, profile: S3StorageProfile, *, access_key: str, secret_key: str, session_token=None):
        """Create a bounded SigV4 client, without ambient credential discovery.

        HTTPS verification cannot be disabled; proxies and redirects to other
        origins are not permitted. SDK import remains optional for local users.
        """
        if any(not isinstance(v, str) or not v.strip() for v in (access_key, secret_key)):
            raise ValueError("S3 requires explicit service credentials")
        if session_token is not None and (not isinstance(session_token, str) or not session_token.strip()):
            raise ValueError("invalid S3 session credentials")
        import boto3
        from botocore.config import Config

        sdk = boto3.session.Session(
            aws_access_key_id=access_key, aws_secret_access_key=secret_key,
            aws_session_token=session_token,
        ).client(
            "s3", endpoint_url=profile.endpoint_url, region_name=profile.region,
            verify=profile.ca_bundle or True,
            config=Config(
                signature_version="s3v4", proxies={},
                connect_timeout=min(5, profile.transfer_timeout_seconds),
                read_timeout=min(10, profile.transfer_timeout_seconds),
                retries={"total_max_attempts": 1}, s3={"addressing_style": "path"},
                request_checksum_calculation="when_required",
                response_checksum_validation="when_required",
            ),
        )
        origin = urlsplit(profile.endpoint_url)

        def require_origin(request, **_):
            target = urlsplit(request.url)
            if (target.scheme, target.hostname, target.port or 443) != (
                origin.scheme, origin.hostname, origin.port or 443
            ):
                raise S3ArtifactStoreError("S3 redirect outside configured endpoint refused")

        sdk.meta.events.register("before-send.s3", require_origin)
        return cls(profile, client=sdk)

    def _location(self, uri, *, write=False, pinned=True):
        try:
            parsed = urlsplit(uri)
            # Python 3.8 treats an empty query as a malformed strict field.
            # Unversioned destinations are valid for conditional writes only;
            # the pinned-read branch below still requires exactly versionId.
            query = parse_qs(parsed.query, keep_blank_values=True, strict_parsing=True) if parsed.query else {}
            if (parsed.scheme != "s3" or parsed.netloc != self.profile.bucket
                    or parsed.fragment or not parsed.path.startswith("/")):
                raise ValueError
            key = unquote(parsed.path[1:], errors="strict")
            if not key or len(key.encode("utf-8")) > 1024 or any(ord(c) < 32 or ord(c) == 127 for c in key):
                raise ValueError
            # Canonical URI encoding avoids alternate encodings of one identity.
            if quote(key, safe="/") != parsed.path[1:]:
                raise ValueError
            prefixes = self.profile.write_prefixes if write else self.profile.read_prefixes
            if not any(key.startswith(p) for p in prefixes):
                raise ValueError
            if pinned:
                if set(query) != {"versionId"} or len(query["versionId"]) != 1:
                    raise ValueError
                version = _version(query["versionId"][0])
            else:
                if query:
                    raise ValueError
                version = None
            return key, version
        except (TypeError, ValueError):
            raise S3ArtifactStoreError("S3 reference is invalid or outside profile scope") from None

    def open_reader(self, uri: str):
        key, version = self._location(uri)
        try:
            response = self._client.get_object(Bucket=self.profile.bucket, Key=key, VersionId=version)
        except Exception:
            raise S3ArtifactStoreError("S3 fixed-version read failed") from None
        body = response.get("Body")
        if (response.get("VersionId") != version or response.get("DeleteMarker")
                or response.get("ContentRange") or type(response.get("ContentLength")) is not int
                or not 0 < response["ContentLength"] <= self.profile.max_object_bytes or body is None):
            if body is not None:
                body.close()
            raise S3ArtifactStoreError("S3 response version or size is invalid")
        return _S3Reader(body, response["ContentLength"], self.profile.transfer_timeout_seconds)

    def download_file(self, uri, destination, *, checksum, size_bytes, cancel_check=None):
        """Commit a verified private copy without replacing any existing file.

        Only this call's temporary file is cleaned on failure. Existing task
        data, models and remote objects are never deleted. No cache trust is
        inferred from a filename or from a previous successful download.
        """
        expected = _checksum(checksum)
        if type(size_bytes) is not int or not 0 < size_bytes <= self.profile.max_object_bytes:
            raise S3ArtifactStoreError("S3 expected size is invalid or exceeds profile limit")
        destination = Path(destination)
        if destination.exists() or destination.is_symlink():
            raise S3ArtifactStoreError("S3 destination already exists; refusing overwrite")
        temporary = None
        try:
            with self.open_reader(uri) as source:
                if source.length != size_bytes:
                    raise S3ArtifactStoreError("S3 expected size differs from response")
                with tempfile.NamedTemporaryFile(dir=destination.parent, prefix=".s3-", suffix=".part", delete=False) as target:
                    temporary = Path(target.name)
                    digest = hashlib.sha256()
                    total = 0
                    while True:
                        if cancel_check:
                            cancel_check()
                        chunk = source.read(1024 * 1024)
                        if not chunk:
                            break
                        total += len(chunk)
                        digest.update(chunk)
                        target.write(chunk)
                    if total != size_bytes or digest.hexdigest() != expected:
                        raise S3ArtifactStoreError("S3 downloaded bytes do not match size/checksum")
                    target.flush()
                    os.fsync(target.fileno())
                if cancel_check:
                    cancel_check()
                # Hard-link commit is atomic and fails if the destination exists;
                # unlike os.replace it cannot overwrite a concurrent publisher.
                os.link(temporary, destination)
        finally:
            if temporary is not None:
                temporary.unlink(missing_ok=True)
        return destination

    def publish_file(self, source: Path, destination_uri: str, *, checksum: str, cancel_check=None) -> str:
        """Single conditional PUT, then pinned full readback; return version URI.

        Lost responses/collisions can be reconciled only by discovering a
        non-null version and reading its exact bytes. A failed/unknown outcome
        never deletes local or remote data. No multipart or model registration.
        """
        from botocore.exceptions import (
            ClientError,
            ConnectionClosedError,
            EndpointConnectionError,
            ReadTimeoutError,
        )

        key, _ = self._location(destination_uri, write=True, pinned=False)
        # A publisher must have explicit read-back scope as well as PUT scope.
        self._location(object_uri(self.profile.bucket, key, "scope-check"))
        expected = _checksum(checksum)
        source = Path(source)
        if source.is_symlink() or not source.is_file():
            raise S3ArtifactStoreError("S3 publication source must be a regular local file")
        with source.open("rb") as stream:
            digest = hashlib.sha256()
            size = 0
            for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                if cancel_check:
                    cancel_check()
                size += len(chunk)
                if size > self.profile.max_object_bytes:
                    raise S3ArtifactStoreError("S3 publication exceeds single-object limit")
                digest.update(chunk)
            if not size or digest.hexdigest() != expected:
                raise S3ArtifactStoreError("S3 publication source checksum differs or is empty")
            stream.seek(0)
            version = None
            if cancel_check:
                cancel_check()
            upload = _CheckedUpload(stream, self.profile.transfer_timeout_seconds, cancel_check)
            try:
                response = self._client.put_object(
                    Bucket=self.profile.bucket, Key=key, Body=upload, ContentLength=size,
                    IfNoneMatch="*", ChecksumSHA256=base64.b64encode(bytes.fromhex(expected)).decode("ascii"),
                    ContentType="application/octet-stream",
                )
                version = _version(response.get("VersionId"))
            except ClientError as exc:
                code = exc.response.get("Error", {}).get("Code")
                status = exc.response.get("ResponseMetadata", {}).get("HTTPStatusCode")
                if (code, status) not in {("PreconditionFailed", 412), ("ConditionalRequestConflict", 409)}:
                    raise S3ArtifactStoreError("S3 conditional publication failed") from None
            except (ReadTimeoutError, ConnectionClosedError, EndpointConnectionError):
                if upload.error:
                    raise upload.error from None
                pass  # Unknown result: discover identity, never blindly overwrite.
            except S3ArtifactStoreError:
                raise
            except Exception:
                if upload.error:
                    raise upload.error from None
                raise S3ArtifactStoreError("S3 conditional publication failed") from None
            if cancel_check:
                cancel_check()
            if version is None:
                try:
                    response = self._client.head_object(Bucket=self.profile.bucket, Key=key)
                    version = _version(response.get("VersionId"))
                    if response.get("ContentLength") != size:
                        raise ValueError
                except Exception:
                    raise S3ArtifactStoreError("S3 publication outcome is unconfirmed; preserve local source") from None
            uri = object_uri(self.profile.bucket, key, version)
            actual = hashlib.sha256()
            with self.open_reader(uri) as reader:
                if reader.length != size:
                    raise S3ArtifactStoreError("S3 published size differs")
                for chunk in iter(lambda: reader.read(1024 * 1024), b""):
                    if cancel_check:
                        cancel_check()
                    actual.update(chunk)
            if actual.hexdigest() != expected:
                raise S3ArtifactStoreError("S3 published checksum differs")
            return uri

    def publish_manifest(self, *, local_root, files, destination_uri, source_run_id, order_checksum):
        """Publish an explicitly selected local file set, then its storage receipt.

        A receipt is NOT a Run transition, trusted-parent signature, business
        registration or recovery permit. The trusted caller owns role selection
        and source authentication. Repeating this call never executes training.
        """
        key, _ = self._location(destination_uri, write=True, pinned=False)
        _checksum(order_checksum)
        if not isinstance(source_run_id, str) or not re.fullmatch(r"[A-Za-z0-9_.-]{1,128}", source_run_id):
            raise S3ArtifactStoreError("invalid S3 publication source Run identity")
        if not isinstance(files, dict) or not 1 <= len(files) <= 32:
            raise S3ArtifactStoreError("S3 publication requires 1..32 explicit roles")
        root = Path(local_root).resolve(strict=True)
        checked = {}
        total = 0
        for role, value in sorted(files.items()):
            if not isinstance(role, str) or not re.fullmatch(r"[A-Za-z][A-Za-z0-9_.-]{0,63}", role):
                raise S3ArtifactStoreError("invalid S3 publication role")
            source = Path(value)
            resolved = source.resolve(strict=True)
            if source.is_symlink() or root not in resolved.parents or not resolved.is_file():
                raise S3ArtifactStoreError("S3 publication source escapes local root")
            digest = hashlib.sha256()
            size = 0
            with resolved.open("rb") as stream:
                for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                    size += len(chunk)
                    total += len(chunk)
                    if size > self.profile.max_object_bytes or total > self.profile.max_publication_bytes:
                        raise S3ArtifactStoreError("S3 publication exceeds configured budget")
                    digest.update(chunk)
            if not size:
                raise S3ArtifactStoreError("S3 publication refuses empty files")
            checked[role] = (resolved, size, "sha256:" + digest.hexdigest())
        objects = {}
        prefix = key.rsplit("/", 1)[0]
        for role, (source, size, checksum) in checked.items():
            destination = f"s3://{self.profile.bucket}/{quote(prefix + '/objects/' + checksum[7:], safe='/')}"
            uri = self.publish_file(source, destination, checksum=checksum)
            objects[role] = {"uri": uri, "size_bytes": size, "checksum": checksum}
        manifest = {
            "schema_version": "s3-file-set-receipt-v1",
            "storage_profile": self.profile.name,
            "source_run_id": source_run_id,
            "order_checksum": order_checksum,
            "objects": objects,
            "qualification": "storage_receipt_only",
        }
        payload = json.dumps(manifest, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")
        checksum = "sha256:" + hashlib.sha256(payload).hexdigest()
        if total + len(payload) > self.profile.max_publication_bytes:
            raise S3ArtifactStoreError("S3 publication including manifest exceeds configured budget")
        with tempfile.TemporaryDirectory(prefix="dsnnml-s3-manifest-") as temporary:
            path = Path(temporary) / "manifest.json"
            path.write_bytes(payload)
            uri = self.publish_file(path, destination_uri, checksum=checksum)
        return {"uri": uri, "size_bytes": len(payload), "checksum": checksum}

    def close(self):
        self._client.close()

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()


class _S3Reader:
    def __init__(self, body, length, timeout):
        self._body = body
        self._length = length
        self._read = 0
        self._deadline = time.monotonic() + timeout

    @property
    def length(self):
        return self._length

    def read(self, size=-1):
        if size is None or size < 0:
            return b"".join(iter(lambda: self.read(1024 * 1024), b""))
        try:
            if time.monotonic() >= self._deadline:
                raise TimeoutError
            data = self._body.read(min(size, 1024 * 1024))
            if time.monotonic() >= self._deadline:
                raise TimeoutError
            self._read += len(data)
            if self._read > self._length or (not data and size != 0 and self._read != self._length):
                raise ValueError
            return data
        except Exception:
            raise S3ArtifactStoreError("S3 body read failed or length differs") from None

    def close(self):
        self._body.close()

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()


def _checksum(value):
    if not isinstance(value, str) or not re.fullmatch(r"sha256:[0-9a-f]{64}", value):
        raise S3ArtifactStoreError("S3 requires a full lowercase sha256 checksum")
    return value[7:]


class _CheckedUpload:
    """Seekable SDK body with cooperative cancellation and an elapsed limit."""

    def __init__(self, stream, timeout, cancel_check):
        self._stream = stream
        self._deadline = time.monotonic() + timeout
        self._cancel_check = cancel_check
        self.error = None

    def read(self, size=-1):
        try:
            if self._cancel_check:
                self._cancel_check()
            if time.monotonic() >= self._deadline:
                raise S3ArtifactStoreError("S3 upload elapsed limit reached")
        except Exception as exc:
            self.error = exc
            raise
        return self._stream.read(size)

    def __getattr__(self, name):
        return getattr(self._stream, name)
