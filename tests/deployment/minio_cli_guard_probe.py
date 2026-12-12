"""Test-only Python audit observer; not an OS sandbox or native I/O tracer."""

import json
import os
import platform
import sys


class BoundaryAttempt(RuntimeError):
    """An observed boundary was rejected before its operation."""


def main():
    # Python 3.8 platform.system() may spawn `uname -p` on Linux (uuid import).
    # Warm only this stdlib cache before observing the CLI/SDK imports. This
    # probe does not claim that its own bootstrap launches zero subprocesses.
    platform.system()
    mode, protected = sys.argv[1:3]
    arguments = sys.argv[3:]
    protected = os.path.normcase(os.path.abspath(protected))
    receipt = {"observed": [], "entry_started": False}

    def reject(category):
        receipt["observed"].append(category)
        raise BoundaryAttempt(category)

    def audit(event, args):
        if event in {"socket.connect", "socket.getaddrinfo",
                     "subprocess.Popen", "os.system", "os.posix_spawn", "os.fork", "os.exec"}:
            reject(event)
        if event == "import" and args[0].split(".")[0] in {"torch", "onnxruntime"}:
            reject("model_import")
        if event == "open" and isinstance(args[0], (str, bytes)):
            path = os.path.normcase(os.path.abspath(os.fsdecode(args[0])))
            if path == protected or path.startswith(protected + os.sep):
                reject("protected_open")

    sys.addaudithook(audit)
    code = 0
    try:
        # Guard SDK construction as well as subsequent Python socket/file access.
        # Patch the external SDK boundary, never the application selection logic.
        import boto3
        import botocore.session

        def client_forbidden(*args, **kwargs):
            reject("sdk_client")

        botocore.session.Session.create_client = client_forbidden
        boto3.client = client_forbidden
        boto3.session.Session.client = client_forbidden
        if mode == "credential":
            with open(os.path.join(protected, "synthetic-secret"), encoding="utf-8") as stream:
                stream.read()
        elif mode == "connect":
            import socket

            with socket.socket() as connection:
                connection.connect(("127.0.0.1", 9))
        elif mode == "dns":
            import socket

            socket.getaddrinfo("probe.invalid", 443)
        elif mode == "process":
            import subprocess

            subprocess.run([sys.executable, "-B", "-c", "raise SystemExit(94)"], check=True)
        elif mode == "sdk":
            boto3.client("s3")
        elif mode == "model":
            __import__("torch")
        elif mode == "entry":
            import runpy

            sys.argv = ["scripts.verify_minio_publication", *arguments]
            receipt["entry_started"] = True
            runpy.run_module("scripts.verify_minio_publication", run_name="__main__")
        else:
            raise ValueError("unsupported probe mode")
    except BoundaryAttempt:
        code = 93
    except SystemExit as exc:
        code = exc.code
    finally:
        print("DSNNML_GUARD=" + json.dumps(receipt, sort_keys=True), file=sys.stderr)
    return code


if __name__ == "__main__":
    sys.exit(main())
