"""Owned real inference CLI lifecycle, shared without pytest dependency."""

import os
import queue
import re
import subprocess
import sys
import threading
import time
from contextlib import contextmanager
from pathlib import Path

import grpc

from dsnnml.inference import inference_pb2_grpc as pb_grpc


def command(root, *models, transition_dir=None):
    result = [sys.executable, "-m", "scripts.serve_inference", "--registry-dir", str(root),
              "--host", "127.0.0.1", "--port", "0"]
    for name, path in models:
        result.extend(["--model", name + "=" + str(path)])
    if transition_dir is not None:
        result.extend(["--transition-dir", str(transition_dir)])
    return result


@contextmanager
def running(root, *models, transition_dir=None):
    process = subprocess.Popen(command(root, *models, transition_dir=transition_dir), cwd=str(Path(__file__).parents[2]),
        stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, encoding="utf-8",
        env=dict(os.environ, PYTHONIOENCODING="utf-8"))
    lines, observed = queue.Queue(), []
    def read():
        for line in process.stdout:
            lines.put(line)
    reader = threading.Thread(target=read, daemon=True)
    reader.start()
    channel = None
    try:
        deadline = time.monotonic() + 30
        while True:
            if time.monotonic() >= deadline:
                raise AssertionError("CLI did not report listener: " + "".join(observed))
            try:
                line = lines.get(timeout=.2)
            except queue.Empty:
                assert process.poll() is None, "CLI exited: " + "".join(observed)
                continue
            observed.append(line)
            # Native gRPC traces include the requested bind address (:0).
            # Discover only the CLI's explicit post-start, allocated endpoint.
            match = re.search(r"InferenceService 已启动 127\.0\.0\.1:([1-9]\d*)（", line)
            if match:
                break
        channel = grpc.insecure_channel("127.0.0.1:" + match.group(1))
        grpc.channel_ready_future(channel).result(timeout=10)
        yield pb_grpc.InferenceServiceStub(channel)
    finally:
        if channel is not None:
            channel.close()
        if process.poll() is None:
            process.terminate()  # Only this test-owned, non-training child process.
            try:
                process.wait(timeout=10)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait(timeout=10)
        reader.join(timeout=5)
        process.stdout.close()
