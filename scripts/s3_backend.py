"""Serve CLI credential boundary for one trusted backend, not user authentication."""

import hmac
import json
import re
from pathlib import Path


def load_backend_secrets(path, *, output):
    from dsnnml.service.s3_service_config import _unique_object

    source = Path(path)
    if not source.is_absolute() or not source.is_file() or source.stat().st_size > 65536:
        raise ValueError("absolute backend secret file required")
    raw = json.loads(source.read_text(encoding="utf-8"), object_pairs_hook=_unique_object)
    keys = {"reader", "writer"} if output else {"reader"}
    if not isinstance(raw, dict) or set(raw) != keys | {"api_token"}:
        raise ValueError("invalid credential roles")
    if not re.fullmatch("[0-9a-f]{64}", raw["api_token"]):
        raise ValueError("expected random 32-byte hex token")
    for role in keys:
        values = raw[role]
        if (not isinstance(values, dict) or not {"access_key", "secret_key"} <= set(values)
                or set(values) - {"access_key", "secret_key", "session_token"}
                or not all(isinstance(v, str) and v.strip() for v in values.values())):
            raise ValueError("invalid credential fields")
    if output and raw["reader"]["access_key"] == raw["writer"]["access_key"]:
        raise ValueError("separate identities required")
    return raw


def writer_provider(path, original):
    """Permit operator rotation of the writer only, under the same approved scope."""
    def read():
        try:
            current = load_backend_secrets(path, output=True)
            if (not hmac.compare_digest(current["api_token"], original["api_token"])
                    or current["reader"] != original["reader"]):
                raise ValueError
            return current["writer"]
        except (OSError, ValueError, TypeError, RecursionError):
            raise ValueError("S3 writer credentials unavailable or backend identity changed") from None
    return read


def backend_only(app, token):
    """Authenticate before request body parsing. Do not buffer training events."""
    from starlette.responses import JSONResponse

    expected = ("Bearer " + token).encode("ascii")

    async def guarded(scope, receive, send):
        if scope["type"] == "websocket":
            await send({"type": "websocket.close", "code": 1008})
            return
        if scope["type"] == "http" and (scope["method"], scope["path"]) != ("GET", "/health"):
            auth = [v for k, v in scope["headers"] if k.lower() == b"authorization"]
            if len(auth) != 1 or not hmac.compare_digest(auth[0], expected):
                response = JSONResponse({"detail": "Backend authentication required"}, status_code=401,
                                        headers={"WWW-Authenticate": "Bearer"})
                await response(scope, receive, send)
                return
        await app(scope, receive, send)
    return guarded
