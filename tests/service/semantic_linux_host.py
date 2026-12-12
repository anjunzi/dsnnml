"""Owned loopback HTTP host for service-exit acceptance; never production."""

import json
import os
import socket
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))


def main():
    from scripts.grpc_process_policy import configure_standalone_linux_grpc
    configure_standalone_linux_grpc()
    import uvicorn

    from dsnnml.service.app import create_app
    from tests.service.semantic_process_boundary import chain_command, worker_command

    root, jobs = Path(sys.argv[1]), Path(sys.argv[2])
    original = subprocess.Popen

    def launch(args, **kwargs):
        command, spec_path = worker_command(args)
        if command is not None:
            assert spec_path is not None, "Linux supervision required"
            spec = json.loads(spec_path.read_text())
            spec["command"] = chain_command(command, root, hold=True)
            spec_path.write_text(json.dumps(spec))
        process = original(args, **kwargs)
        if command is not None:
            (root / "guardian.json").write_text(json.dumps({"pid": process.pid, "proof": args[-1],
                                                          "report": command[-1]}))
        return process

    subprocess.Popen = launch
    sock = socket.socket()
    sock.bind(("127.0.0.1", 0))
    sock.listen(16)

    class Server(uvicorn.Server):
        async def startup(self, sockets=None):
            await super().startup(sockets=sockets)
            (root / "ready.json").write_text(json.dumps({"port": sock.getsockname()[1], "pid": os.getpid()}))

    server = Server(uvicorn.Config(create_app(jobs_dir=jobs), log_level="error", access_log=False))
    server.run(sockets=[sock])


if __name__ == "__main__":
    main()
