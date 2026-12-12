"""Production HTTPS object-gateway adapter for remote Worker artifacts."""

from __future__ import annotations

import base64
import hashlib
import math
import ssl
import typing as _typing
from pathlib import Path
from typing import BinaryIO, Iterable
from urllib.parse import urlsplit

import httpx

_CHUNK_SIZE = 1024 * 1024


class HTTPSArtifactStoreError(RuntimeError):
    """A stable storage-boundary failure without credential-bearing URLs."""


class _HTTPArtifactReader:
    """Small blocking file-like wrapper around one streamed HTTP response."""

    def __init__(self, response: httpx.Response) -> None:
        self._response = response
        self._chunks = (
            iter((response.content,))
            if response.is_stream_consumed
            else response.iter_raw(chunk_size=_CHUNK_SIZE)
        )
        self._buffer = bytearray()
        self._closed = False

    def read(self, size: int = -1) -> bytes:
        if self._closed:
            raise ValueError("I/O operation on closed remote artifact reader")
        if size == 0:
            return b""
        if size < 0:
            payload = bytes(self._buffer)
            self._buffer.clear()
            return payload + b"".join(self._chunks)
        while len(self._buffer) < size:
            try:
                self._buffer.extend(next(self._chunks))
            except StopIteration:
                break
        payload = bytes(self._buffer[:size])
        del self._buffer[:size]
        return payload

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        self._response.close()

    def __enter__(self) -> _HTTPArtifactReader:
        return self

    def __exit__(self, exc_type, exc_value, traceback) -> None:
        del exc_type, exc_value, traceback
        self.close()


class HTTPSRemoteArtifactStore:
    """Stream artifacts through an allowlisted immutable HTTPS gateway.

    The gateway must honor ``If-None-Match: *`` for publication and expose an
    ``X-Content-SHA256`` or RFC ``Digest`` header when a conditional write
    reports that the object already exists.  Unknown collisions fail closed.
    """

    def __init__(
        self,
        *,
        allowed_origins: Iterable[str],
        ca_bundle: _typing.Union[str, Path],
        certificate: _typing.Union[_typing.Union[str, Path], None] = None,
        private_key: _typing.Union[_typing.Union[str, Path], None] = None,
        timeout_seconds: float = 30.0,
    ) -> None:
        origins = self._normalize_origins(allowed_origins)
        ca_path = self._existing_file("ca_bundle", ca_bundle)
        if (certificate is None) != (private_key is None):
            raise ValueError(
                "HTTPS artifact certificate and private_key must be configured together"
            )
        context = ssl.create_default_context(cafile=str(ca_path))
        context.minimum_version = ssl.TLSVersion.TLSv1_2
        if certificate is not None and private_key is not None:
            context.load_cert_chain(
                certfile=str(self._existing_file("certificate", certificate)),
                keyfile=str(self._existing_file("private_key", private_key)),
            )
        self._initialize(
            allowed_origins=origins,
            timeout_seconds=timeout_seconds,
            client=httpx.Client(verify=context, follow_redirects=False),
        )

    @classmethod
    def for_test(
        cls,
        *,
        allowed_origins: Iterable[str],
        transport: httpx.BaseTransport,
        timeout_seconds: float = 30.0,
    ) -> HTTPSRemoteArtifactStore:
        instance = cls.__new__(cls)
        instance._initialize(
            allowed_origins=cls._normalize_origins(allowed_origins),
            timeout_seconds=timeout_seconds,
            client=httpx.Client(transport=transport, follow_redirects=False),
        )
        return instance

    def _initialize(
        self,
        *,
        allowed_origins: _typing.FrozenSet[str],
        timeout_seconds: float,
        client: httpx.Client,
    ) -> None:
        if (
            not isinstance(timeout_seconds, (int, float))
            or isinstance(timeout_seconds, bool)
            or timeout_seconds <= 0
            or not math.isfinite(timeout_seconds)
        ):
            client.close()
            raise ValueError("HTTPS artifact timeout_seconds must be finite and positive")
        self.allowed_origins = allowed_origins
        self.timeout_seconds = float(timeout_seconds)
        self._client = client

    @staticmethod
    def _existing_file(name: str, value: _typing.Union[str, Path]) -> Path:
        path = Path(value)
        if not path.is_file():
            raise FileNotFoundError(f"HTTPS artifact {name} does not exist: {path}")
        return path

    @classmethod
    def _normalize_origins(cls, values: Iterable[str]) -> _typing.FrozenSet[str]:
        if isinstance(values, (str, bytes)):
            raise TypeError("HTTPS artifact allowed_origins must be an iterable")
        origins = frozenset(cls._origin(value) for value in values)
        if not origins:
            raise ValueError("HTTPS artifact allowed_origins cannot be empty")
        return origins

    @staticmethod
    def _origin(uri: str) -> str:
        if not isinstance(uri, str):
            raise TypeError("HTTPS artifact URI must be a string")
        parsed = urlsplit(uri)
        if (
            parsed.scheme.lower() != "https"
            or not parsed.hostname
            or parsed.username is not None
            or parsed.password is not None
            or parsed.fragment
        ):
            raise ValueError("HTTPS artifact URI must use a credential-free https origin")
        port = parsed.port or 443
        return f"https://{parsed.hostname.lower()}:{port}"

    def _validate_uri(self, uri: str) -> None:
        if self._origin(uri) not in self.allowed_origins:
            raise ValueError("HTTPS artifact URI origin is not allowlisted")

    def open_reader(self, uri: str) -> BinaryIO:
        self._validate_uri(uri)
        try:
            request = self._client.build_request("GET", uri, timeout=self.timeout_seconds)
            response = self._client.send(
                request,
                stream=True,
                follow_redirects=False,
            )
        except httpx.RequestError as exc:
            raise HTTPSArtifactStoreError("HTTPS artifact download request failed") from exc
        if response.status_code != 200:
            status_code = response.status_code
            response.close()
            raise HTTPSArtifactStoreError(
                f"HTTPS artifact download returned status {status_code}"
            )
        return _HTTPArtifactReader(response)  # type: ignore[return-value]

    def publish_file(
        self,
        source: Path,
        destination_uri: str,
        *,
        checksum: str,
    ) -> None:
        self._validate_uri(destination_uri)
        source_path = Path(source).resolve(strict=True)
        if not source_path.is_file():
            raise ValueError("HTTPS artifact publication source must be a file")
        expected_hex = self._checksum_hex(checksum)
        if self._sha256(source_path) != expected_hex:
            raise ValueError("HTTPS artifact publication source checksum mismatch")
        digest_value = base64.b64encode(bytes.fromhex(expected_hex)).decode("ascii")
        headers = {
            "If-None-Match": "*",
            "Digest": f"sha-256={digest_value}",
            "X-Content-SHA256": expected_hex,
            "Content-Type": "application/octet-stream",
        }
        try:
            with source_path.open("rb") as stream:
                response = self._client.put(
                    destination_uri,
                    content=stream,
                    headers=headers,
                    timeout=self.timeout_seconds,
                )
        except httpx.RequestError as exc:
            raise HTTPSArtifactStoreError("HTTPS artifact publication failed") from exc
        if response.status_code in {200, 201, 204}:
            return
        if response.status_code in {409, 412} and self._existing_checksum(
            destination_uri
        ) == expected_hex:
            return
        raise HTTPSArtifactStoreError(
            f"HTTPS artifact publication returned status {response.status_code}"
        )

    def _existing_checksum(self, uri: str) -> str:
        try:
            response = self._client.head(
                uri,
                headers={"Cache-Control": "no-cache"},
                timeout=self.timeout_seconds,
            )
        except httpx.RequestError as exc:
            raise HTTPSArtifactStoreError(
                "HTTPS artifact collision could not be reconciled"
            ) from exc
        if response.status_code != 200:
            return ""
        explicit = response.headers.get("x-content-sha256", "").strip().lower()
        if len(explicit) == 64 and all(character in "0123456789abcdef" for character in explicit):
            return explicit
        digest = response.headers.get("digest", "")
        for item in digest.split(","):
            name, separator, encoded = item.strip().partition("=")
            if separator and name.lower() == "sha-256":
                try:
                    raw = base64.b64decode(encoded, validate=True)
                except (ValueError, TypeError):
                    return ""
                return raw.hex() if len(raw) == 32 else ""
        return ""

    @staticmethod
    def _checksum_hex(checksum: str) -> str:
        prefix, separator, value = checksum.partition(":")
        normalized = value.lower()
        if (
            separator != ":"
            or prefix.lower() != "sha256"
            or len(normalized) != 64
            or any(character not in "0123456789abcdef" for character in normalized)
        ):
            raise ValueError("HTTPS artifact checksum must be SHA-256")
        return normalized

    @staticmethod
    def _sha256(path: Path) -> str:
        digest = hashlib.sha256()
        with path.open("rb") as stream:
            for chunk in iter(lambda: stream.read(_CHUNK_SIZE), b""):
                digest.update(chunk)
        return digest.hexdigest()

    def close(self) -> None:
        self._client.close()

    def __enter__(self) -> HTTPSRemoteArtifactStore:
        return self

    def __exit__(self, exc_type, exc_value, traceback) -> None:
        del exc_type, exc_value, traceback
        self.close()
