"""Inject file faults into real candidate workers without replacing supervision."""
import json
import os
from multiprocessing.process import BaseProcess
from pathlib import Path


def install(monkeypatch, jobs, control):
    start, armed = BaseProcess.start, []

    def launch(process, *args, **kwargs):
        for workspace in jobs.iterdir():
            if not workspace.is_dir() or workspace.name in armed:
                continue
            status = workspace / "status.json"
            order = workspace / "order.json"
            if not status.is_file() or not order.is_file():
                continue
            if json.loads(status.read_text())["status"] != "running":
                continue
            nodes = json.loads(order.read_text())["recipe_snapshot"]["nodes"]
            if len(nodes) != 1 or nodes[0]["component"] != "SACAgent" or "incremental" not in nodes[0]["parameters"]:
                continue
            stages = [json.loads(p.read_text()) for p in (workspace / "stages").glob("*.json")]
            if not any(s["component"] == "SACAgent" and s["status"] == "running" for s in stages):
                continue
            armed.append(workspace.name)
            with monkeypatch.context() as environment:
                environment.setenv("DSNNML_TEST_SAC_CANDIDATE_FAULT", json.dumps(dict(
                    root=str(control.parent), workspace=str(workspace), control=str(control))))
                environment.setenv("PYTHONPATH", str(Path(__file__).parent / "sac_candidate_fault_site")
                                   + os.pathsep + os.environ.get("PYTHONPATH", ""))
                return start(process, *args, **kwargs)
        return start(process, *args, **kwargs)

    monkeypatch.setattr(BaseProcess, "start", launch)
    return armed
