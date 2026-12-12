"""Reviewed cuDNN expectation reaches the build command; never invoke Docker."""
import json
from pathlib import Path

import pytest

from scripts import audit_documentation, offline_delivery
from tests.deployment.test_offline_delivery import inputs


@pytest.mark.parametrize("value", [None, True, False, 0, -1, 90100.0, "90100", 100000000,
                                  "90100');print('unexpected')#"])
def test_cuda_runtime_expectation_rejected_before_preparation(tmp_path, monkeypatch, value):
    root, path = inputs(tmp_path)
    config = json.loads(path.read_text("utf-8"))
    if value is None:
        config["cuda"].pop("cudnn_version", None)
    else:
        config["cuda"]["cudnn_version"] = value
    path.write_text(json.dumps(config), encoding="utf-8")
    monkeypatch.setattr(offline_delivery, "git_identity", lambda *_: pytest.fail("reached preparation"))
    output = tmp_path / "not-created"
    with pytest.raises(ValueError, match="cudnn_version"):
        offline_delivery.prepare(root, path, offline_delivery.sha(path), output, allow_uncommitted=True)
    assert not output.exists()


def test_build_preview_passes_the_bound_runtime_expectation(tmp_path, monkeypatch):
    root, path = inputs(tmp_path)
    config = json.loads(path.read_text("utf-8"))
    config["cuda"]["cudnn_version"] = 90100
    offline_delivery.config_inputs(config, root)
    plan = {"config": config, "source": {"commit": "synthetic", "clean": True}}
    monkeypatch.setattr(offline_delivery, "verify", lambda *_: plan)
    monkeypatch.setattr(offline_delivery, "docker_info", lambda *_: pytest.fail("Docker inspected"))
    monkeypatch.setattr(offline_delivery, "run_logged", lambda *_: pytest.fail("Docker executed"))
    result = offline_delivery.build(tmp_path / "preview", "a" * 64, dry_run=True)
    assert result["executed"] is False and result["production_approved"] is False
    cpu, gpu = result["commands"]
    assert "CUDNN_VERSION=90100" not in cpu
    assert gpu.count("CUDNN_VERSION=90100") == 1
    assert gpu[gpu.index("CUDNN_VERSION=90100") - 1] == "--build-arg"
    assert not (tmp_path / "preview").exists()


def test_dockerfile_checks_cudnn_argument_before_installing():
    root = Path(__file__).resolve().parents[2]
    text = (root / "deployment/docker/Dockerfile.gpu.offline").read_text("utf-8")
    assert text.index('test -n "${CUDNN_VERSION}"') < text.index("python -m pip install")
    assert "int(os.environ['CUDNN_VERSION'])" in text
    assert "int('${CUDNN_VERSION}')" not in text


def test_documentation_inventory_describes_benchmark_scope():
    content = audit_documentation.render([])
    scope = next(line for line in content.splitlines() if line.startswith("覆盖根目录"))
    assert "benchmark" in scope
