from __future__ import annotations

import json
import typing as _typing
from pathlib import Path
from typing import Sequence

import pytest

from dsnnml.service import docker_isolation_cli
from dsnnml.service.docker_isolation import (
    DockerCommandResult,
    DockerIsolationConfig,
    DockerWorkerIsolation,
    load_docker_isolation_config,
)
from dsnnml.service.docker_isolation_cli import write_new_json

CONTAINER_ID = "a" * 64
LABELS = {
    "com.dsnnml.project": "dsnnml",
    "com.dsnnml.role": "remote-worker",
    "com.dsnnml.worker-id": "worker-01",
}


class ScriptedRunner:
    def __init__(self, results: Sequence[DockerCommandResult]) -> None:
        self.results = list(results)
        self.commands: _typing.List[_typing.Tuple[str, ...]] = []

    def run(self, command, *, timeout_seconds):
        self.commands.append(tuple(command))
        assert timeout_seconds == 60.0
        if not self.results:
            raise AssertionError("unexpected Docker command")
        return self.results.pop(0)


def _config(executable: Path) -> DockerIsolationConfig:
    return DockerIsolationConfig(
        docker_executable=executable,
        required_labels=(
            ("com.dsnnml.project", "dsnnml"),
            ("com.dsnnml.role", "remote-worker"),
        ),
        worker_id_label="com.dsnnml.worker-id",
        stop_timeout_seconds=30,
        command_timeout_seconds=60,
    )


def _result(stdout: str = "", returncode: int = 0) -> DockerCommandResult:
    return DockerCommandResult(returncode=returncode, stdout=stdout)


def _inspect(*, running: bool, labels=None, finished_at="2026-08-10T01:02:03.123456789Z"):
    return json.dumps(
        [
            {
                "Id": CONTAINER_ID,
                "Config": {"Labels": labels or LABELS},
                "State": {"Running": running, "FinishedAt": finished_at},
            }
        ]
    )


@pytest.fixture
def executable(tmp_path: Path) -> Path:
    path = tmp_path / "docker"
    path.write_text("test", encoding="utf-8")
    return path.resolve()


def test_query_running_container_is_not_isolated(executable: Path):
    runner = ScriptedRunner([_result(CONTAINER_ID), _result(_inspect(running=True))])

    result = DockerWorkerIsolation(_config(executable), runner).query("worker-01")

    assert result.adapter_response() == {
        "schema_version": "1.0",
        "worker_id": "worker-01",
        "isolated": False,
        "reason": "matching Worker container is still running",
    }
    assert all("--filter" in command for command in runner.commands[:1])


def test_query_stopped_container_returns_normalized_process_exit_evidence(executable: Path):
    runner = ScriptedRunner([_result(CONTAINER_ID), _result(_inspect(running=False))])

    result = DockerWorkerIsolation(_config(executable), runner).query("worker-01")

    assert result.isolated is True
    assert result.evidence.confirmed_at == "2026-08-10T01:02:03.123456Z"
    assert result.evidence.reference == (
        f"docker://{CONTAINER_ID}@2026-08-10T01:02:03.123456Z"
    )


def test_query_missing_container_fails_closed(executable: Path):
    result = DockerWorkerIsolation(
        _config(executable), ScriptedRunner([_result("")])
    ).query("worker-01")

    assert result.isolated is False
    assert "not found" in result.reason


def test_query_multiple_containers_is_rejected(executable: Path):
    runner = ScriptedRunner([_result(f"{CONTAINER_ID}\n{'b' * 64}\n")])

    with pytest.raises(RuntimeError, match="multiple"):
        DockerWorkerIsolation(_config(executable), runner).query("worker-01")


def test_changed_labels_are_rejected_before_evidence(executable: Path):
    labels = dict(LABELS, **{"com.dsnnml.role": "api"})
    runner = ScriptedRunner(
        [_result(CONTAINER_ID), _result(_inspect(running=False, labels=labels))]
    )

    with pytest.raises(RuntimeError, match="labels"):
        DockerWorkerIsolation(_config(executable), runner).query("worker-01")


def test_isolate_preview_never_stops_container(executable: Path):
    runner = ScriptedRunner([_result(CONTAINER_ID), _result(_inspect(running=True))])

    result = DockerWorkerIsolation(_config(executable), runner).isolate(
        "worker-01", apply=False
    )

    assert result.isolated is False
    assert len(runner.commands) == 2
    assert not any("stop" in command for command in runner.commands)


def test_isolate_apply_stops_and_reinspects_same_container(executable: Path):
    runner = ScriptedRunner(
        [
            _result(CONTAINER_ID),
            _result(_inspect(running=True)),
            _result(CONTAINER_ID),
            _result(_inspect(running=False)),
        ]
    )

    result = DockerWorkerIsolation(_config(executable), runner).isolate(
        "worker-01", apply=True
    )

    assert result.isolated is True
    stop = runner.commands[2]
    assert stop[-5:] == ("container", "stop", "--time", "30", CONTAINER_ID)
    assert runner.commands[3][-1] == CONTAINER_ID


def test_isolate_kills_if_container_remains_running(executable: Path):
    runner = ScriptedRunner(
        [
            _result(CONTAINER_ID),
            _result(_inspect(running=True)),
            _result(CONTAINER_ID),
            _result(_inspect(running=True)),
            _result(CONTAINER_ID),
            _result(_inspect(running=False)),
        ]
    )

    result = DockerWorkerIsolation(_config(executable), runner).isolate(
        "worker-01", apply=True
    )

    assert result.isolated is True
    assert "kill" in runner.commands[4]


def test_isolate_fails_if_container_survives_kill(executable: Path):
    runner = ScriptedRunner(
        [
            _result(CONTAINER_ID),
            _result(_inspect(running=True)),
            _result(CONTAINER_ID),
            _result(_inspect(running=True)),
            _result(CONTAINER_ID),
            _result(_inspect(running=True)),
        ]
    )

    with pytest.raises(RuntimeError, match="still running"):
        DockerWorkerIsolation(_config(executable), runner).isolate(
            "worker-01", apply=True
        )


def test_invalid_worker_identity_is_rejected_before_docker(executable: Path):
    runner = ScriptedRunner([])

    with pytest.raises(ValueError, match="identity"):
        DockerWorkerIsolation(_config(executable), runner).query("worker 01")
    assert runner.commands == []


def test_load_config_is_strict(tmp_path: Path, executable: Path):
    path = tmp_path / "config.json"
    path.write_text(
        json.dumps(
            {
                "schema_version": "1.0",
                "docker_executable": str(executable),
                "required_labels": {
                    "com.dsnnml.project": "dsnnml",
                    "com.dsnnml.role": "remote-worker",
                },
                "worker_id_label": "com.dsnnml.worker-id",
                "stop_timeout_seconds": 30,
                "command_timeout_seconds": 60,
            }
        ),
        encoding="utf-8",
    )

    loaded = load_docker_isolation_config(path)

    assert loaded.docker_executable == executable
    assert dict(loaded.required_labels)["com.dsnnml.project"] == "dsnnml"


def test_evidence_writer_refuses_overwrite(tmp_path: Path):
    path = tmp_path / "evidence.json"
    payload = {"schema_version": "1.0", "observations": []}
    write_new_json(path, payload)

    assert json.loads(path.read_text(encoding="utf-8")) == payload
    with pytest.raises(FileExistsError, match="overwrite"):
        write_new_json(path, payload)


@pytest.mark.parametrize("option", ["apply", "output"])
def test_cli_rejects_incomplete_apply_before_constructing_isolation(tmp_path, monkeypatch, option):
    def forbidden(*args, **kwargs):
        pytest.fail("invalid apply arguments must not load config or construct isolation")

    monkeypatch.setattr(docker_isolation_cli, "load_docker_isolation_config", forbidden)
    monkeypatch.setattr(docker_isolation_cli, "DockerWorkerIsolation", forbidden)
    arguments = ["--config", str(tmp_path / "absent.json"),
                 "--worker-id", "worker-01", "isolate"]
    arguments += ["--apply"] if option == "apply" else ["--output", str(tmp_path / "proof.json")]
    with pytest.raises(ValueError, match="must be provided together"):
        docker_isolation_cli.main(arguments)
    assert not (tmp_path / "proof.json").exists()
