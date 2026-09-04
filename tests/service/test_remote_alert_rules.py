from __future__ import annotations

from pathlib import Path

import yaml

RULES = Path(__file__).parents[2] / "configs" / "prometheus" / "remote_execution_alerts.yml"


def test_remote_alert_rules_cover_production_failure_modes():
    payload = yaml.safe_load(RULES.read_text(encoding="utf-8"))
    groups = payload["groups"]
    assert len(groups) == 1
    assert groups[0]["name"] == "dsnnml-remote-execution"
    rules = {rule["alert"]: rule for rule in groups[0]["rules"]}
    assert set(rules) == {
        "DSNNMLRemoteExpiredLeases",
        "DSNNMLRemoteNoOnlineWorkers",
        "DSNNMLRemoteCapacityExhausted",
        "DSNNMLRemoteQueueAgeHigh",
        "DSNNMLRemoteControlServerErrors",
        "DSNNMLRemoteOutboxBacklog",
        "DSNNMLRemoteCertificateExpiryWarning",
        "DSNNMLRemoteCertificateExpiryCritical",
    }
    assert "dsnnml_remote_expired_leases" in rules["DSNNMLRemoteExpiredLeases"]["expr"]
    assert "dsnnml_remote_workers" in rules["DSNNMLRemoteNoOnlineWorkers"]["expr"]
    assert "dsnnml_remote_worker_slots" in rules["DSNNMLRemoteCapacityExhausted"]["expr"]
    assert "status=~\"5..\"" in rules["DSNNMLRemoteControlServerErrors"]["expr"]
    assert rules["DSNNMLRemoteCertificateExpiryCritical"]["labels"]["severity"] == "critical"
    for rule in rules.values():
        assert rule["for"]
        assert rule["labels"]["owner"] == "algorithm-service"
        assert rule["annotations"]["summary"]
        assert rule["annotations"]["runbook"]
