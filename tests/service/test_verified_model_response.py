"""Small transport-fault simulations, not capacity or model acceptance tests."""

import asyncio
import io

import pytest

from dsnnml.service.app import _VerifiedModelResponse


@pytest.mark.parametrize("spec", ["2.0", "2.4"])
@pytest.mark.parametrize("fault", ["none", "headers", "body", "read", "cancel"])
def test_private_stream_closed_for_every_transport_exit(spec, fault):
    class Stream(io.BytesIO):
        def read(self, *args):
            if fault == "read":
                raise OSError("simulated private stream read failure")
            return super().read(*args)

    stream = Stream(b"verified bytes")
    response = _VerifiedModelResponse(stream, "model.onnx")
    sent = []

    async def receive():
        await asyncio.Event().wait()

    async def send(message):
        if fault == "headers" and message["type"] == "http.response.start":
            raise OSError("disconnected before headers")
        if fault == "body" and message["type"] == "http.response.body":
            raise OSError("disconnected during body")
        if fault == "cancel":
            raise asyncio.CancelledError()
        sent.append(message)

    async def run():
        await response({"type": "http", "asgi": {"spec_version": spec}}, receive, send)

    error = None
    try:
        asyncio.run(run())
    except BaseException as exc:
        error = exc
    if fault == "none":
        assert error is None
    elif fault != "cancel":
        assert error is not None
    assert stream.closed
    if fault == "none":
        assert b"".join(item.get("body", b"") for item in sent) == b"verified bytes"


def test_disconnect_before_iteration_closes_unread_stream():
    stream = io.BytesIO(b"unread verified bytes")
    response = _VerifiedModelResponse(stream, "model.onnx")

    async def receive():
        return {"type": "http.disconnect"}

    async def send(message):
        await asyncio.Event().wait()

    asyncio.run(response({"type": "http", "asgi": {"spec_version": "2.0"}}, receive, send))
    assert stream.closed
