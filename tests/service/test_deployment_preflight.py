from __future__ import annotations

import json
import stat
from datetime import datetime, timezone
from pathlib import Path

import pytest

from dsnnml.service.deployment_preflight import (
    CommandObservation,
    DeploymentHostProbe,
    DeploymentHostSnapshot,
    DeploymentPreflight,
    DeploymentPreflightConfig,
    DirectoryObservation,
    _runtime_identity_can_write,
    load_deployment_preflight_config,
)


def _files(tmp_path: Path):
    result = {}
    for name in ("docker", "findmnt", "compose.yaml", "service.env"):
        path = (tmp_path / name).resolve()
        path.write_text("test", encoding="utf-8")
        result[name] = path
    isolation = (tmp_path / "isolation.json").resolve()
    isolation.write_text(
        json.dumps(
            {
                "schema_version": "1.0",
                "docker_executable": str(result["docker"]),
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
    result["isolation.json"] = isolation
    return result


def _config(tmp_path: Path) -> DeploymentPreflightConfig:
    files = _files(tmp_path)
    directories = tuple((tmp_path / name).resolve() for name in ("jobs", "control"))
    for path in directories:
        path.mkdir()
    return DeploymentPreflightConfig(
        docker_executable=files["docker"],
        findmnt_executable=files["findmnt"],
        compose_file=files["compose.yaml"],
        env_file=files["service.env"],
        isolation_config=files["isolation.json"],
        integration_network="platform_integration",
        runtime_uid=10001,
        runtime_gid=10001,
        data_directories=directories,
        command_timeout_seconds=30,
    )


def _compose():
    security = {
        "image": "registry.example/dsnnml@sha256:" + "a" * 64,
        "read_only": True,
        "cap_drop": ["ALL"],
        "security_opt": ["no-new-privileges:true"],
        "pids_limit": 512,
        "cpus": 2.0,
        "mem_limit": 1024,
        "volumes": [],
    }
    return {
        "services": {
            "api": dict(security),
            "remote-control": dict(security, profiles=["remote-preview"]),
            "remote-worker-cpu": dict(
                security,
                profiles=["remote-preview"],
                labels={
                    "com.dsnnml.project": "dsnnml",
                    "com.dsnnml.role": "remote-worker",
                    "com.dsnnml.worker-id": "worker-01",
                },
            ),
        },
        "networks": {"core": {"internal": True}, "remote": {"internal": True}},
    }


def _snapshot(
    config,
    *,
    compose=None,
    system="Linux",
    os_id="ubuntu",
    filesystem="ext4",
    kernel_release="6.8.0-generic",
):
    directories = tuple(
        DirectoryObservation(
            str(path), True, True, 10001, 10001, True, filesystem
        )
        for path in config.data_directories
    )
    available = CommandObservation(True, {"version": "test"}, "")
    return DeploymentHostSnapshot(
        system=system,
        os_id=os_id,
        os_version_id="22.04",
        python_version="3.8.20",
        kernel_release=kernel_release,
        directories=directories,
        docker_server=available,
        compose_version=available,
        compose_config=CommandObservation(True, compose or _compose(), ""),
        integration_network=CommandObservation(True, [{"Name": "platform_integration"}], ""),
    )


def _report(config, snapshot):
    return DeploymentPreflight().evaluate(
        config,
        snapshot,
        observed_at=datetime(2026, 8, 10, tzinfo=timezone.utc),
    )


@pytest.mark.parametrize("version", ["3.12.16", "3.11.10", "3.13.0"])
def test_other_python_lines_fail_the_current_preflight(tmp_path, version):
    from dataclasses import replace

    config = _config(tmp_path)
    report = _report(config, replace(_snapshot(config), python_version=version))
    payload = report.to_dict()
    assert payload["passed"] is False
    check = next(item for item in payload["checks"] if item["check_id"] == "python_3_8")
    assert check["passed"] is False


def test_happy_snapshot_passes_all_read_only_checks(tmp_path: Path):
    config = _config(tmp_path)

    report = _report(config, _snapshot(config))

    assert report.passed is True
    assert len(report.checks) == 11
    assert report.to_dict()["remote_executor_registered"] is False
    assert report.to_dict()["schema_version"] == "3.0"
    assert report.to_dict()["scope"] == "ubuntu_docker_read_only_preflight"
    assert report.to_dict()["host"]["environment_kind"] == "native_linux"
    assert report.to_dict()["target_environment_pending"] == [
        "D5_certificate_rotation_and_revocation",
        "D6_alert_delivery_and_recovery",
    ]


@pytest.mark.parametrize("kernel_release", ["6.8.0-generic", "6.6.0-microsoft-standard-WSL2"])
def test_emitted_report_matches_current_json_contract(tmp_path, kernel_release):
    import jsonschema

    config = _config(tmp_path)
    payload = _report(config, _snapshot(config, kernel_release=kernel_release)).to_dict()
    schema = json.loads((Path(__file__).parents[2] / "contracts/deployment-preflight-report.schema.json").read_text("utf-8"))
    validator = jsonschema.Draft202012Validator(schema)
    validator.check_schema(schema)
    validator.validate(payload)
    # A historical Python 3.12 report cannot silently acquire the current contract.
    historical = dict(payload, schema_version="2.0")
    assert not validator.is_valid(historical)


def test_host_probe_expands_remote_profile_only_for_static_render(
    tmp_path: Path, monkeypatch
):
    config = _config(tmp_path)
    commands = []

    def observe(_self, _config, command, _failure_reason):
        commands.append(tuple(command))
        return CommandObservation(True, {}, "")

    monkeypatch.setattr(DeploymentHostProbe, "_json_command", observe)
    monkeypatch.setattr(DeploymentHostProbe, "_text_command", lambda *args: "ext4")

    DeploymentHostProbe().capture(config)

    compose_command = next(command for command in commands if "config" in command)
    assert compose_command[1:4] == ("compose", "--profile", "remote-preview")
    assert "up" not in compose_command
    assert commands == [
        (str(config.docker_executable), "version", "--format", "{{json .Server}}"),
        (str(config.docker_executable), "compose", "version", "--format", "json"),
        (str(config.docker_executable), "compose", "--profile", "remote-preview",
         "--env-file", str(config.env_file), "-f", str(config.compose_file),
         "config", "--format", "json"),
        (str(config.docker_executable), "network", "inspect", config.integration_network),
    ]


@pytest.mark.parametrize(
    ("system", "os_id"),
    [("Windows", ""), ("Linux", "debian")],
)
def test_non_ubuntu_host_fails(system, os_id, tmp_path: Path):
    config = _config(tmp_path)

    report = _report(config, _snapshot(config, system=system, os_id=os_id))

    assert report.passed is False
    assert next(row for row in report.checks if row.check_id == "host_os").passed is False


def test_wsl_is_rejected_by_default_production_mode(tmp_path: Path):
    config = _config(tmp_path)
    snapshot = _snapshot(config, kernel_release="5.15.0-microsoft-standard-WSL2")

    report = _report(config, snapshot)

    assert report.passed is False
    assert report.to_dict()["scope"] == "ubuntu_docker_read_only_preflight"
    assert report.to_dict()["host"]["environment_kind"] == "wsl"


def test_explicit_wsl_prevalidation_has_non_production_scope(tmp_path: Path):
    config = _config(tmp_path)
    snapshot = _snapshot(config, kernel_release="5.15.0-microsoft-standard-WSL2")

    report = DeploymentPreflight().evaluate(
        config,
        snapshot,
        mode="wsl-prevalidation",
        observed_at=datetime(2026, 8, 10, tzinfo=timezone.utc),
    )

    assert report.passed is True
    assert report.to_dict()["scope"] == "wsl_docker_read_only_prevalidation"
    assert report.to_dict()["host"]["environment_kind"] == "wsl"


def test_network_filesystem_fails_closed(tmp_path: Path):
    config = _config(tmp_path)

    report = _report(config, _snapshot(config, filesystem="nfs4"))

    check = next(row for row in report.checks if row.check_id == "local_data_directories")
    assert check.passed is False
    assert "filesystem" in check.detail


def test_wrong_directory_owner_fails_closed(tmp_path: Path):
    config = _config(tmp_path)
    snapshot = _snapshot(config)
    bad = list(snapshot.directories)
    bad[0] = DirectoryObservation(bad[0].path, True, True, 0, 0, True, "ext4")
    snapshot = DeploymentHostSnapshot(**{**snapshot.__dict__, "directories": tuple(bad)})

    report = _report(config, snapshot)

    assert "owner" in next(
        row.detail for row in report.checks if row.check_id == "local_data_directories"
    )


@pytest.mark.parametrize(
    ("mode", "owner_uid", "owner_gid", "runtime_uid", "runtime_gid", "expected"),
    [
        (stat.S_IWUSR, 10001, 10001, 10001, 10001, True),
        (stat.S_IWGRP, 20000, 10001, 10001, 10001, True),
        (stat.S_IWOTH, 20000, 20000, 10001, 10001, True),
        (stat.S_IWGRP | stat.S_IWOTH, 10001, 10001, 10001, 10001, False),
        (stat.S_IRUSR | stat.S_IXUSR, 10001, 10001, 10001, 10001, False),
    ],
)
def test_runtime_write_check_uses_posix_identity_class(
    mode, owner_uid, owner_gid, runtime_uid, runtime_gid, expected
):
    assert _runtime_identity_can_write(
        mode, owner_uid, owner_gid, runtime_uid, runtime_gid
    ) is expected


def test_mutable_image_reference_fails_closed(tmp_path: Path):
    config = _config(tmp_path)
    compose = _compose()
    compose["services"]["api"]["image"] = "registry.example/dsnnml:latest"

    report = _report(config, _snapshot(config, compose=compose))

    assert next(row for row in report.checks if row.check_id == "immutable_images").passed is False


def test_docker_socket_mount_fails_closed(tmp_path: Path):
    config = _config(tmp_path)
    compose = _compose()
    compose["services"]["api"]["volumes"] = [
        {"source": "/var/run/docker.sock", "target": "/var/run/docker.sock"}
    ]

    report = _report(config, _snapshot(config, compose=compose))

    assert next(row for row in report.checks if row.check_id == "container_security").passed is False


def test_remote_service_without_profile_fails_closed(tmp_path: Path):
    config = _config(tmp_path)
    compose = _compose()
    compose["services"]["remote-control"]["profiles"] = []

    report = _report(config, _snapshot(config, compose=compose))

    assert next(row for row in report.checks if row.check_id == "remote_opt_in").passed is False


def test_worker_label_mismatch_fails_closed(tmp_path: Path):
    config = _config(tmp_path)
    compose = _compose()
    compose["services"]["remote-worker-cpu"]["labels"]["com.dsnnml.role"] = "api"

    report = _report(config, _snapshot(config, compose=compose))

    assert next(row for row in report.checks if row.check_id == "isolation_labels").passed is False


def test_wrong_integration_network_identity_fails_closed(tmp_path: Path):
    config = _config(tmp_path)
    snapshot = _snapshot(config)
    snapshot = DeploymentHostSnapshot(
        **{
            **snapshot.__dict__,
            "integration_network": CommandObservation(True, [{"Name": "other"}], ""),
        }
    )

    report = _report(config, snapshot)

    check = next(row for row in report.checks if row.check_id == "integration_network")
    assert check.passed is False


def test_unavailable_compose_produces_complete_failed_report(tmp_path: Path):
    config = _config(tmp_path)
    snapshot = _snapshot(config)
    snapshot = DeploymentHostSnapshot(
        **{
            **snapshot.__dict__,
            "compose_config": CommandObservation(False, None, "compose unavailable"),
        }
    )

    report = _report(config, snapshot)

    assert report.passed is False
    assert len(report.checks) == 11
    assert all(not row.passed for row in report.checks[-5:])


def test_load_config_rejects_unknown_fields(tmp_path: Path):
    config = _config(tmp_path)
    path = tmp_path / "preflight.json"
    payload = {
        "schema_version": "1.0",
        "docker_executable": str(config.docker_executable),
        "findmnt_executable": str(config.findmnt_executable),
        "compose_file": str(config.compose_file),
        "env_file": str(config.env_file),
        "isolation_config": str(config.isolation_config),
        "integration_network": config.integration_network,
        "runtime_uid": config.runtime_uid,
        "runtime_gid": config.runtime_gid,
        "data_directories": [str(item) for item in config.data_directories],
        "command_timeout_seconds": 30,
        "unexpected": True,
    }
    path.write_text(json.dumps(payload), encoding="utf-8")

    with pytest.raises(ValueError, match="unknown or missing"):
        load_deployment_preflight_config(path)
