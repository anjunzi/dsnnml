"""Synthetic immutable delivery fixtures; no Docker, installation or training."""
import json
import shutil
import subprocess
import sys
import zipfile
from pathlib import Path

import pytest

from scripts import environment_reuse as reuse
from scripts import split_delivery as split
from scripts.split_delivery_verify import checksum_text, inventory, sha, verify_package
from tests.deployment.test_split_delivery import cli as verify_cli
from tests.deployment.test_split_delivery import environment

ROOT = Path(__file__).resolve().parents[2]


def write(path, value):
    path.write_text(json.dumps(value), encoding="utf-8")


def reseal(root, name, value):
    value["files"] = {k: v for k, v in inventory(root).items() if k not in {name, "SHA256SUMS"}}
    write(root / name, value)
    pin = sha(root / name)
    (root / "SHA256SUMS").write_bytes(checksum_text(dict(value["files"], **{name: pin})).encode("utf-8"))
    return pin


@pytest.fixture
def case(tmp_path):
    env, pin = environment(tmp_path)
    runtime = reuse.read_json(env / "environment-manifest.json")
    runtime.update(base={"reference": "python:test", "image_id": "sha256:" + "1" * 64},
                   dependency_inputs=dict(cpu="2" * 64, cuda="3" * 64, cuda_lock="4" * 64))
    pin = reseal(env, "environment-manifest.json", runtime)
    baseline = tmp_path / "baseline"
    source = baseline / "source"
    (source / "deployment/docker").mkdir(parents=True)
    (source / "dsnnml").mkdir()
    (source / "dsnnml/__init__.py").write_text('import math\n__version__ = "0.1.16"\nVALUE = 1\n', encoding="utf-8")
    for name in ("pyproject.toml", "requirements.txt", "requirements-py38.txt", "requirements-cuda-py38.txt"):
        shutil.copyfile(ROOT / name, source / name)
    # Freeze the fixture's historical package version independently of HEAD.
    from dsnnml import __version__
    project = source / "pyproject.toml"
    project.write_bytes(project.read_bytes().replace(
        f'version = "{__version__}"'.encode(), b'version = "0.1.16"', 1))
    for path in (ROOT / "deployment/docker").iterdir():
        if path.name.startswith("requirements") and path.suffix == ".lock" or path.name.startswith("Dockerfile.runtime") or path.name == "Dockerfile.application":
            shutil.copyfile(path, source / "deployment/docker" / path.name)
    (source / "deployment/validation").mkdir()
    shutil.copyfile(ROOT / "deployment/validation/requirements-s3-py38.txt",
                    source / "deployment/validation/requirements-s3-py38.txt")
    result = split.seal(baseline, "dsnnml_release", environment_sha256=pin,
                        environment_images={k: v["image_id"] for k, v in runtime["images"].items()},
                        source_commit="a" * 40)
    candidate = tmp_path / "candidate"
    shutil.copytree(source, candidate)
    catalog = tmp_path / "catalog.json"
    registry = dict(schema_version="1.0", production_approved=False,
        environment=dict(delivery_version="ENV-PY38-LINUX-AMD64-20261113.1", manifest_sha256=pin,
                         python="3.8.20", platform="linux/amd64", image_ids={k: v["image_id"] for k, v in runtime["images"].items()}),
        release=dict(delivery_version="REL-0.1.16-20261113.1", package_version="0.1.16",
                     manifest_sha256=result["manifest_sha256"], source_commit="a" * 40,
                     requires_environment_version="ENV-PY38-LINUX-AMD64-20261113.1",
                     requires_environment_manifest_sha256=pin))
    write(catalog, registry)
    return dict(source=candidate, baseline=baseline, environment=env, catalog=catalog,
                catalog_pin=sha(catalog), version="REL-0.1.16-20261114.1")


def run_cli(case):
    names = dict(source="source", baseline="baseline-release", environment="environment",
                 catalog="catalog", catalog_pin="catalog-sha256", version="release-version")
    args = [sys.executable, "-B", "-m", "scripts.environment_reuse"]
    for key, name in names.items():
        args.extend(["--" + name, str(case[key])])
    return subprocess.run(args, cwd=ROOT, capture_output=True, text=True, timeout=30)


def test_unchanged_environment_allows_code_docs_and_new_release(case):
    before = inventory(case["environment"])
    (case["source"] / "dsnnml/__init__.py").write_text('import math\n__version__ = "0.1.16"\nVALUE = 2\n', encoding="utf-8")
    (case["source"] / "README.md").write_text("new documentation", encoding="utf-8")
    result = run_cli(case)
    assert result.returncode == 0, result.stdout + result.stderr
    report = json.loads(result.stdout)
    assert report["reusable"] and report["offline_application_acceptance_required"]
    assert not report["preparation_config_checked"] and not report["production_approved"]
    assert inventory(case["environment"]) == before


def test_software_version_alone_does_not_require_new_environment(case):
    path = case["source"] / "pyproject.toml"
    path.write_text(path.read_text(encoding="utf-8").replace('version = "0.1.16"', 'version = "0.1.17"'), encoding="utf-8")
    path = case["source"] / "dsnnml/__init__.py"
    path.write_text(path.read_text(encoding="utf-8").replace('"0.1.16"', '"0.1.17"'), encoding="utf-8")
    case["version"] = "REL-0.1.17-20261114.1"
    assert reuse.check(**case)["reusable"]


def test_independent_s3_lock_change_requires_environment_review(case):
    """Declared extras alone do not bind their separately pinned dependencies."""
    name = "deployment/validation/requirements-s3-py38.txt"
    path = case["source"] / name
    path.write_text(path.read_text(encoding="utf-8").replace("jmespath==1.0.1", "jmespath==1.0.0"), encoding="utf-8")
    before = inventory(case["environment"])
    result = run_cli(case)
    assert result.returncode == 2, result.stdout + result.stderr
    report = json.loads(result.stdout)
    assert report["reusable"] is False
    assert "runtime_input:" + name in report["differences"]
    assert inventory(case["environment"]) == before


def test_s3_offline_lock_changes_require_review_without_mutating_environment(case):
    name = "deployment/docker/requirements-s3-py38.lock"
    path = case["source"] / name
    path.write_text(path.read_text(encoding="utf-8").replace("jmespath==1.0.1", "jmespath==1.0.0"), encoding="utf-8")
    before = inventory(case["environment"])
    report = reuse.check(**case)
    assert report["reusable"] is False and report["decision"] == "review_required"
    assert "runtime_input:" + name in report["differences"]
    assert inventory(case["environment"]) == before


def test_release_selection_keeps_s3_contract_and_lock_without_creating_an_archive():
    from scripts.build_release_bundle import collect_files

    names = {path.relative_to(ROOT).as_posix() for path in collect_files(ROOT)}
    assert {"deployment/docker/requirements-s3-py38.lock",
            "contracts/python-wheelhouse-s3-manifest.schema.json"} <= names


@pytest.mark.parametrize("change", ["new_profile", "removed_profile", "retained_python312"])
def test_independent_profile_inventory_is_scoped_and_fail_closed(case, change):
    root = case["source"] / "deployment/validation"
    name = "deployment/validation/requirements-s3-py38.txt"
    if change == "removed_profile":
        (case["source"] / name).unlink()  # Only this test's synthetic candidate.
    else:
        name = "deployment/validation/requirements-" + (
            "extra-py38.txt" if change == "new_profile" else "s3-py312.txt")
        (case["source"] / name).write_text("synthetic-dependency==1.0\n", encoding="utf-8")
    assert root.is_dir()
    result = run_cli(case)
    report = json.loads(result.stdout)
    assert result.returncode == (0 if change == "retained_python312" else 2), report
    if change == "retained_python312":
        assert report["reusable"] and name not in report["runtime_inputs"]
    else:
        assert report["reusable"] is False
        assert "runtime_input:" + name in report["differences"]


def test_python312_environment_identity_cannot_be_reused_by_python38(case):
    registry = reuse.read_json(case["catalog"])
    registry["environment"]["delivery_version"] = "ENV-PY312-LINUX-AMD64-20261122.1"
    registry["release"]["requires_environment_version"] = registry["environment"]["delivery_version"]
    write(case["catalog"], registry)
    case["catalog_pin"] = sha(case["catalog"])
    result = run_cli(case)
    assert result.returncode == 1
    report = json.loads(result.stdout)
    assert report["reusable"] is False
    assert "unsupported environment version" in report["error"]


def test_package_and_module_versions_must_agree(case):
    path = case["source"] / "dsnnml/__init__.py"
    path.write_text('__version__ = "0.1.15"', encoding="utf-8")
    with pytest.raises(ValueError, match="__version__ differs"):
        reuse.check(**case)


@pytest.mark.parametrize("change", ["lock", "cuda", "base_recipe", "gpu_recipe", "python", "feature",
    "new_lock", "missing_lock", "new_import", "dynamic_import", "native_call", "process_call", "native_payload", "build_hook"])
def test_runtime_changes_do_not_silently_reuse(case, change):
    root = case["source"]
    files = dict(lock="deployment/docker/requirements-service-py38.lock", cuda="requirements-cuda-py38.txt",
                 base_recipe="deployment/docker/Dockerfile.runtime", gpu_recipe="deployment/docker/Dockerfile.runtime.gpu",
                 python="pyproject.toml", feature="deployment/docker/requirements-grpc-py38.lock",
                 new_lock="deployment/docker/requirements-new.lock")
    if change in files:
        path = root / files[change]
        path.write_text((path.read_text(encoding="utf-8") if path.exists() else "") + "\n# runtime changed\n", encoding="utf-8")
    elif change == "native_payload":
        (root / "dsnnml/libnew.so").write_bytes(b"native synthetic placeholder")
    elif change == "build_hook":
        (root / "setup.py").write_text("# additional build hook", encoding="utf-8")
    elif change == "missing_lock":
        (root / "deployment/docker/requirements-fmu-py38.lock").unlink()
    else:
        text = dict(new_import="import missing_library", dynamic_import="__import__('new_library')",
                    native_call="ctypes.CDLL('libnew.so')", process_call="subprocess.run(['new-program'])")[change]
        (root / "dsnnml/new.py").write_text(text, encoding="utf-8")
    result = run_cli(case)
    assert result.returncode == (1 if change == "missing_lock" else 2), result.stdout
    assert json.loads(result.stdout)["reusable"] is False


@pytest.mark.parametrize("version", ["REL-0.1.16-20261113.1", "REL-0.1.16-20261112.9",
    "REL-0.1.17-20261114.1", "REL-0.1.16-20261314.1", "../bad", "REL-0.1.16-20261114.0"])
def test_version_reuse_downgrade_or_mismatch_rejected(case, version):
    case["version"] = version
    assert run_cli(case).returncode == 1


@pytest.mark.parametrize("kind", ["catalog", "baseline", "environment", "catalog_binding"])
def test_tampering_or_wrong_binding_rejected(case, kind):
    if kind == "catalog_binding":
        registry = reuse.read_json(case["catalog"])
        registry["release"]["requires_environment_version"] = "ENV-PY38-LINUX-AMD64-20261114.1"
        write(case["catalog"], registry)
        case["catalog_pin"] = sha(case["catalog"])
    else:
        path = dict(catalog=case["catalog"], baseline=case["baseline"] / "source/requirements.txt",
                    environment=case["environment"] / "images.tar")[kind]
        with path.open("ab") as stream:
            stream.write(b"tampered")
    assert run_cli(case).returncode == 1


def test_pinned_zip_check_does_not_extract_or_claim_new_image_acceptance(case, tmp_path):
    archive = tmp_path / "environment.zip"
    with zipfile.ZipFile(archive, "x") as output:
        for path in case["environment"].rglob("*"):
            if path.is_file():
                output.write(path, "environment/" + path.relative_to(case["environment"]).as_posix())
    registry = reuse.read_json(case["catalog"])
    registry["environment"].update(sha256=sha(archive), size_bytes=archive.stat().st_size)
    write(case["catalog"], registry)
    case.update(environment=archive, catalog_pin=sha(case["catalog"]))
    before = sorted(str(p) for p in tmp_path.rglob("*"))
    result = run_cli(case)
    assert result.returncode == 0, result.stdout + result.stderr
    assert "not_fresh_image_acceptance" in json.loads(result.stdout)["environment_verification"]
    assert sorted(str(p) for p in tmp_path.rglob("*")) == before
    with archive.open("ab") as stream:
        stream.write(b"changed")
    assert run_cli(case).returncode == 1


@pytest.mark.parametrize("change", ["base", "dependency", "source"])
def test_release_refusal_precedes_docker_and_output(case, tmp_path, monkeypatch, change):
    runtime = reuse.read_json(case["environment"] / "environment-manifest.json")
    config = dict(python_base=runtime["base"], cpu=dict(manifest_sha256="2" * 64),
                  cuda=dict(manifest_sha256="3" * 64, lock_sha256="4" * 64))
    if change == "base":
        config["python_base"] = {"reference": "other", "image_id": "sha256:" + "5" * 64}
    elif change == "dependency":
        config["cuda"]["lock_sha256"] = "5" * 64
    else:
        (case["source"] / "requirements.txt").write_text("changed", encoding="utf-8")
    prep = tmp_path / "prep"
    prep.mkdir()
    shutil.copytree(case["source"], prep / "context")
    monkeypatch.setattr(split.old, "verify", lambda *a: dict(source=dict(clean=True), config=config))
    monkeypatch.setattr(split.old, "docker_info", lambda *a: pytest.fail("Docker must not be invoked"))
    output = tmp_path / "new-release"
    with pytest.raises(ValueError, match="environment reuse refused"):
        split.release(prep, "f" * 64, case["environment"], sha(case["environment"] / "environment-manifest.json"),
                      output, baseline_release=case["baseline"], catalog=case["catalog"],
                      catalog_sha256=case["catalog_pin"], release_version=case["version"])
    assert not output.exists()


def test_wheel_dependency_metadata_must_match_baseline(tmp_path):
    (tmp_path / "wheel").mkdir()
    def wheel(path, version, dep):
        with zipfile.ZipFile(path, "w") as output:
            output.writestr("dsnnml-" + version + ".dist-info/METADATA",
                "Name: dsnnml\nVersion: " + version + "\nRequires-Python: >=3.12\nRequires-Dist: " + dep + "\n")
    base, new = tmp_path / "wheel/base.whl", tmp_path / "new.whl"
    wheel(base, "0.1.16", "numpy>=1.24")
    wheel(new, "0.1.17", "numpy>=1.24")
    assert len(reuse.verify_wheel_reuse(tmp_path, new, "0.1.17")) == 64
    wheel(new, "0.1.17", "new-library>=1")
    with pytest.raises(ValueError, match="dependency declarations"):
        reuse.verify_wheel_reuse(tmp_path, new, "0.1.17")


def test_fresh_release_cannot_relabel_a_legacy_environment(case, tmp_path):
    from tests.deployment.test_offline_delivery import inputs, prepare

    root, config = inputs(tmp_path)
    prep = tmp_path / "prep"
    assert prepare(root, config, prep).returncode == 0
    plan = reuse.read_json(prep / "plan.json")
    plan["source"].update(clean=True, commit="a" * 40)
    write(prep / "plan.json", plan)
    out = tmp_path / "unexpected"
    result = subprocess.run([
        sys.executable, "-B", "-m", "scripts.split_delivery", "release",
        "--preparation", str(prep), "--plan-sha256", sha(prep / "plan.json"),
        "--environment", str(case["environment"]), "--environment-sha256",
        sha(case["environment"] / "environment-manifest.json"), "--output", str(out),
        "--catalog", str(case["catalog"]), "--catalog-sha256", case["catalog_pin"],
        "--release-version", case["version"], "--new-environment-version", "ENV-PY38-LINUX-AMD64-20261114.1",
    ], cwd=ROOT, capture_output=True, text=True, timeout=30)
    assert result.returncode != 0 and "new environment binding differs" in result.stderr
    assert not out.exists()


def test_new_environment_rejects_a_different_plan_before_export(tmp_path):
    from tests.deployment.test_offline_delivery import inputs, prepare

    root, config = inputs(tmp_path)
    prep = tmp_path / "prep"
    assert prepare(root, config, prep).returncode == 0
    records = tmp_path / "records"
    records.mkdir()
    write(records / "config.json", reuse.read_json(config))
    output = tmp_path / "unexpected"
    result = subprocess.run([
        sys.executable, "-B", "-m", "scripts.split_delivery", "environment",
        "--runtime-records", str(records), "--output", str(output),
        "--preparation", str(prep), "--plan-sha256", "4" * 64,
        "--environment-version", "ENV-PY38-LINUX-AMD64-20261213.1",
    ], cwd=ROOT, capture_output=True, text=True, timeout=30)
    assert result.returncode != 0 and "SHA256 mismatch" in result.stderr
    assert not output.exists()


def test_fresh_pair_must_share_environment_version_and_build_plan(case, tmp_path):
    env = case["environment"]
    runtime = reuse.read_json(env / "environment-manifest.json")
    runtime.update(environment_version="ENV-PY38-LINUX-AMD64-20261114.1",
                   plan_sha256="6" * 64, contract_sha256="7" * 64)
    pin = reseal(env, "environment-manifest.json", runtime)
    folder = tmp_path / "fresh"
    folder.mkdir()
    (folder / "wheel").mkdir()
    wheel = folder / "wheel/demo.whl"
    wheel.write_bytes(b"synthetic wheel")
    write(folder / "wheel-identity.json", {"wheel_sha256": sha(wheel)})
    identity = dict(mode="new_environment", package_version="0.1.16", release_version=case["version"],
                    environment_version=runtime["environment_version"], plan_sha256=runtime["plan_sha256"],
                    contract_sha256=runtime["contract_sha256"], wheel_dependency_contract_sha256="9" * 64)
    manifest = dict(schema_version="1.0", kind="dsnnml_release", python="3.8.20", platform="linux/amd64",
                    production_approved=False, delivery_identity=identity, environment_sha256=pin,
                    wheel_sha256=sha(wheel), environment_images={k: v["image_id"] for k, v in runtime["images"].items()})

    def check():
        rel = reseal(folder, "release-manifest.json", manifest)
        return verify_cli("--environment", env, "--environment-sha256", pin,
                          "--release", folder, "--release-sha256", rel,
                          "--environment-version", runtime["environment_version"], "--release-version", case["version"])

    result = check()
    assert result.returncode == 0, result.stdout
    for key in ("plan_sha256", "contract_sha256", "environment_version"):
        identity[key] = "1" * 64 if key != "environment_version" else "ENV-PY38-LINUX-AMD64-20261115.1"
        assert check().returncode == 1
        identity[key] = runtime[key]
    wheel.write_bytes(b"substituted after identity audit")
    assert check().returncode == 1


def test_new_release_identity_is_verified_and_wrong_expected_version_refused(case, tmp_path):
    report = reuse.check(**case)
    report.update(preparation_config_checked=True, wheel_dependency_contract_sha256="5" * 64)
    folder = tmp_path / "release-new"
    folder.mkdir()
    write(folder / "environment-reuse.json", report)
    identity = {k: report[k] for k in ("environment_version", "release_version", "package_version",
                                      "baseline_release_sha256", "contract_sha256")}
    identity["reuse_report_sha256"] = sha(folder / "environment-reuse.json")
    result = split.seal(folder, "dsnnml_release", delivery_identity=identity,
                        environment_sha256=report["environment_sha256"], environment_images=report["environment_images"])
    args = ["--environment", case["environment"], "--environment-sha256", report["environment_sha256"],
            "--release", folder, "--release-sha256", result["manifest_sha256"],
            "--environment-version", report["environment_version"], "--release-version", report["release_version"]]
    verified = verify_cli(*args)
    assert verified.returncode == 0
    assert json.loads(verified.stdout)["version_identity_verified"] is True
    assert json.loads(verified.stdout)["expected_versions_checked"] is True
    args[-1] = "REL-0.1.16-20261115.1"
    assert verify_cli(*args).returncode == 1
    manifest = reuse.read_json(folder / "release-manifest.json")
    manifest["delivery_identity"]["environment_version"] = "ENV-PY38-LINUX-AMD64-20261115.1"
    pin = reseal(folder, "release-manifest.json", manifest)
    with pytest.raises(ValueError, match="identity differs"):
        verify_package(folder, pin, "dsnnml_release")


@pytest.mark.parametrize("change", ["none", "wheel_dependency", "source_after_gate"])
def test_release_builder_carries_gate_and_preserves_partial_failures(case, tmp_path, monkeypatch, change):
    def wheel(path, payload, dep="numpy>=1.24"):
        with zipfile.ZipFile(path, "x") as archive:
            archive.writestr("dsnnml/__init__.py", payload)
            archive.writestr("dsnnml-0.1.16.dist-info/METADATA",
                "Name: dsnnml\nVersion: 0.1.16\nRequires-Python: >=3.12\nRequires-Dist: " + dep + "\n")
    (case["baseline"] / "wheel").mkdir()
    wheel(case["baseline"] / "wheel/base.whl", (case["baseline"] / "source/dsnnml/__init__.py").read_bytes())
    registry = reuse.read_json(case["catalog"])
    registry["release"]["manifest_sha256"] = reseal(case["baseline"], "release-manifest.json",
                                                     reuse.read_json(case["baseline"] / "release-manifest.json"))
    write(case["catalog"], registry)
    case["catalog_pin"] = sha(case["catalog"])
    prep = tmp_path / "prepared"
    prep.mkdir()
    shutil.copytree(case["source"], prep / "context")
    context = prep / "context"
    (context / "scripts").mkdir()
    for name in ("split_delivery_verify.py", "offline_delivery_archive.py"):
        shutil.copyfile(ROOT / "scripts" / name, context / "scripts" / name)
    for name in ("compose.offline.yaml", "compose.offline.gpu.yaml", "compose.offline.s3.yaml", "offline.env.example",
                 "start-offline.sh", "QUICKSTART_OFFLINE.md"):
        shutil.copyfile(ROOT / "deployment/docker" / name, context / "deployment/docker" / name)
    write(context / "delivery-source-manifest.json", dict(files=inventory(context)))
    runtime = reuse.read_json(case["environment"] / "environment-manifest.json")
    config = dict(python_base=runtime["base"], cpu=dict(manifest_sha256="2" * 64),
                  cuda=dict(manifest_sha256="3" * 64, lock_sha256="4" * 64), samples=dict(sha256="6" * 64))
    monkeypatch.setattr(split.old, "verify", lambda *a: dict(source=dict(clean=True, commit="b" * 40), config=config, samples={}))
    monkeypatch.setattr(split.old, "docker_info", lambda *a: dict(Id=runtime["images"]["cpu"]["image_id"]))
    output = tmp_path / "new-release"
    def build(command, *args):
        assert "--network=none" in command and "--pull=never" in command
        wheel(output / "wheel/dsnnml.whl", (output / "source/dsnnml/__init__.py").read_bytes(),
              "new-library>=1" if change == "wheel_dependency" else "numpy>=1.24")
        if change == "source_after_gate":
            (output / "source/requirements.txt").write_bytes(b"changed")
    monkeypatch.setattr(split.old, "run_logged", build)
    kwargs = dict(baseline_release=case["baseline"], catalog=case["catalog"],
                  catalog_sha256=case["catalog_pin"], release_version=case["version"])
    args = (prep, "f" * 64, case["environment"], registry["environment"]["manifest_sha256"], output)
    if change != "none":
        with pytest.raises(ValueError, match="dependency declarations|source changed"):
            split.release(*args, **kwargs)
        assert (output / "wheel/dsnnml.whl").is_file()
        assert not (output / "release-manifest.json").exists()
    else:
        result = split.release(*args, **kwargs)
        manifest = verify_package(output, result["manifest_sha256"], "dsnnml_release")
        assert manifest["delivery_identity"]["release_version"] == case["version"]
        report = reuse.read_json(output / "environment-reuse.json")
        assert report["preparation_config_checked"] and report["wheel_dependency_contract_sha256"]
