"""Isolated dependency/import probe, not a production or full-model approval.

No training, actual jobs, network requests, or production environment mutation.
The caller must provision a separate environment and run pip check separately.
"""

import argparse
import hashlib
import importlib
import json
import platform
import ssl
from importlib.metadata import metadata, version
from pathlib import Path

from packaging.requirements import Requirement
from packaging.specifiers import SpecifierSet
from packaging.utils import canonicalize_name


def inspect_candidate(requirements):
    # Keep the checked requirements and receipt identity on the same snapshot.
    candidate = requirements.read_bytes()
    expected_pins, seen = [], set()
    for line in candidate.decode("utf-8").splitlines():
        line = line.split("#", 1)[0].strip()
        if not line:
            continue
        expected = Requirement(line)
        specifiers = list(expected.specifier)
        if (expected.url or expected.extras or expected.marker or len(specifiers) != 1
                or specifiers[0].operator != "==" or "*" in specifiers[0].version):
            raise ValueError("candidate requires one exact version per package")
        name = canonicalize_name(expected.name)
        if name in seen:
            raise ValueError("duplicate candidate package: " + name)
        seen.add(name)
        expected_pins.append(expected)
    if not expected_pins:
        raise ValueError("empty candidate requirements")
    pins = []
    for expected in expected_pins:
        actual = version(expected.name)
        if not expected.specifier.contains(actual):
            raise ValueError(f"candidate version mismatch: {expected.name}")
        supported = metadata(expected.name).get("Requires-Python", "")
        if supported and not SpecifierSet(supported).contains(platform.python_version()):
            raise ValueError(f"candidate interpreter mismatch: {expected.name}")
        pins.append({"package": expected.name, "version": actual})
    import tomli as tomllib

    project = tomllib.loads((Path(__file__).resolve().parents[1] / "pyproject.toml").read_text(encoding="utf-8"))["project"]
    declared = project["dependencies"] + project["optional-dependencies"]["service"] + project["optional-dependencies"]["inference"]
    checked = []
    for raw in declared:
        requirement = Requirement(raw)
        if requirement.marker and not requirement.marker.evaluate():
            continue
        if not requirement.specifier.contains(version(requirement.name)):
            raise ValueError(f"project dependency mismatch: {requirement.name}")
        checked.append(raw)
    modules = [
        "onnx", "torch", "numpy", "scipy", "pandas", "pyarrow", "onnxruntime",
        "yaml", "fastapi", "uvicorn", "httpx", "grpc", "grpc_tools.protoc",
        "cryptography.hazmat.primitives.asymmetric.rsa", "optuna", "sqlalchemy",
        "alembic", "boto3", "botocore", "urllib3", "dsnnml.service.app",
    ]
    for module in modules:
        importlib.import_module(module)
    import numpy as np
    import optuna
    import torch

    bridge = torch.from_numpy(np.array([1., 2.], dtype=np.float64))
    assert bridge.square().numpy().tolist() == [1., 4.]
    # Exercise SQLAlchemy/Alembic dependency integration, not TPE execution.
    storage = optuna.storages.RDBStorage("sqlite:///:memory:")
    try:
        study = optuna.create_study(storage=storage, sampler=optuna.samplers.RandomSampler(seed=1))
        assert study.trials == []
    finally:
        storage.remove_session()
        storage.engine.dispose()
    return {
        "scope": "isolated_runtime_dependencies_and_imports",
        "python": platform.python_version(), "platform": platform.platform(),
        "openssl": ssl.OPENSSL_VERSION,
        "candidate_sha256": hashlib.sha256(candidate).hexdigest(),
        "packages": pins, "project_requirements_checked": checked, "imported_modules": modules,
        "checks": ["exact_pins", "requires_python", "project_base_service_inference",
                   "native_imports", "numpy_torch_bridge", "optuna_empty_sqlite_study"],
        "training_executed": False, "tpe_execution_started": False,
        "production_approved": False,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--requirements", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    args = parser.parse_args()
    if args.report.exists():
        raise ValueError("existing report must be preserved")
    result = inspect_candidate(args.requirements)
    with args.report.open("x", encoding="utf-8") as stream:
        json.dump(result, stream, ensure_ascii=False, indent=2)
        stream.write("\n")
    print(json.dumps({"python": result["python"], "packages": len(result["packages"]),
                      "imports": len(result["imported_modules"]), "checks": result["checks"]}))


if __name__ == "__main__":
    main()
