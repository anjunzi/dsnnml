"""Read-only, pinned-baseline environment reuse gate. No Docker or installation.

This is a conservative change gate, not proof of arbitrary dynamic/native runtime
compatibility. A passing result still requires offline application acceptance.
"""
import argparse
import ast
import hashlib
import json
import re
import zipfile
from pathlib import Path

from scripts.offline_delivery import bound, plain
from scripts.split_delivery_verify import _unique, sha, verify_environment, verify_package


def digest_json(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"),
                                     ensure_ascii=True).encode()).hexdigest()


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"), object_pairs_hook=_unique)


def source_contract(root):
    """Select only source inputs; never traverse outputs, environments or task data."""
    root = Path(root).absolute()
    paths = {root / "pyproject.toml"}
    paths.update(root.glob("requirements*.txt"))
    # Independent controlled 3.8 profiles (currently S3) also bind transitive
    # pins absent from wheel extras. Optional for historical releases: adding,
    # removing or changing one must yield review_required, not silent reuse.
    paths.update((root / "deployment/validation").glob("requirements*-py38*.txt"))
    docker = root / "deployment/docker"
    paths.update(docker.glob("requirements*.lock"))
    paths.update(docker.glob("Dockerfile.runtime*"))
    paths.add(docker / "Dockerfile.application")
    paths.update(root / name for name in ("setup.py", "setup.cfg", "Pipfile", "Pipfile.lock",
                                         "poetry.lock", "uv.lock") if (root / name).exists())
    required = {"pyproject.toml", "requirements.txt", "requirements-py38.txt",
                "requirements-cuda-py38.txt", "deployment/docker/Dockerfile.runtime",
                "deployment/docker/Dockerfile.runtime.gpu",
                "deployment/docker/requirements-service-py38.lock",
                "deployment/docker/requirements-grpc-py38.lock",
                "deployment/docker/requirements-optuna-py38.lock",
                "deployment/docker/requirements-fmu-py38.lock"}
    names = {p.relative_to(root).as_posix() for p in paths}
    if not required <= names:
        raise ValueError("missing runtime contract files: " + str(sorted(required - names)))
    inputs, snapshot = {}, {}
    package_version = None
    for path in sorted(paths):
        plain(path)
        name = path.relative_to(root).as_posix()
        raw = path.read_bytes()
        snapshot[name] = hashlib.sha256(raw).hexdigest()
        if name == "pyproject.toml":
            text = raw.decode("utf-8").replace("\r\n", "\n")
            section = re.search(r"(?ms)^\[project\]\s*\n(.*?)(?=^\[|\Z)", text)
            matches = list(re.finditer(r'^version\s*=\s*"(\d+\.\d+\.\d+)"\s*$',
                                       section[1] if section else "", re.M))
            if len(matches) != 1:
                raise ValueError("one explicit project package version required")
            match = matches[0]
            package_version = match[1]
            start, end = section.start(1) + match.start(), section.start(1) + match.end()
            # A software patch version alone does not change the environment.
            raw = (text[:start] + 'version = "<release-version>"' + text[end:]).encode()
        inputs[name] = hashlib.sha256(raw).hexdigest()
    imports, sensitive, native = set(), set(), {}
    for path in (root / "dsnnml").rglob("*"):
        if path.is_file() and path.suffix.lower() in {".so", ".dll", ".pyd", ".dylib", ".a", ".lib"}:
            plain(path)
            name = path.relative_to(root).as_posix()
            native[name] = snapshot[name] = sha(path)
    modules = sorted((root / "dsnnml").rglob("*.py"))
    if root / "dsnnml/__init__.py" not in modules:
        raise ValueError("algorithm package identity missing")
    for path in modules:
        plain(path)
        raw = path.read_bytes()
        snapshot[path.relative_to(root).as_posix()] = hashlib.sha256(raw).hexdigest()
        tree = ast.parse(raw, filename=str(path))
        if path == root / "dsnnml/__init__.py":
            versions = [node.value.value for node in tree.body if isinstance(node, ast.Assign)
                        and any(isinstance(t, ast.Name) and t.id == "__version__" for t in node.targets)
                        and isinstance(node.value, ast.Constant)]
            if versions != [package_version]:
                raise ValueError("dsnnml.__version__ differs from pyproject software version")
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                imports.update(a.name.split(".")[0] for a in node.names)
            elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
                imports.add(node.module.split(".")[0])
            elif isinstance(node, ast.Call):
                name = getattr(node.func, "id", getattr(node.func, "attr", ""))
                if name in {"__import__", "import_module", "CDLL", "PyDLL", "LoadLibrary",
                            "dlopen", "Popen", "system", "exec", "eval", "run",
                            "check_call", "check_output"}:
                    sensitive.add(ast.dump(node, include_attributes=False))
    contract = dict(runtime_inputs=inputs, import_roots=sorted(imports),
                    dynamic_native_process_calls=sorted(sensitive), native_payloads=native)
    return dict(contract=contract, fingerprint=digest_json(contract),
                source_snapshot_sha256=digest_json(snapshot), snapshot=snapshot, package_version=package_version)


def environment_metadata(path, entry):
    path = Path(path)
    if path.is_dir():
        return verify_environment(path, entry["manifest_sha256"]), "full_directory_and_image_archive"
    # A previously accepted ZIP may be retained without extracting several GB.
    # Pin the ENTIRE transport file; do not claim a fresh image-tar semantic check.
    bound(path, entry["sha256"])
    if path.stat().st_size != entry["size_bytes"]:
        raise ValueError("environment archive size differs")
    with zipfile.ZipFile(path) as archive:
        entries = [i for i in archive.infolist() if i.filename.endswith("/environment-manifest.json")]
        if len(entries) != 1 or entries[0].file_size > 4 * 1024 * 1024:
            raise ValueError("ambiguous environment manifest in pinned ZIP")
        raw = archive.read(entries[0])
    if hashlib.sha256(raw).hexdigest() != entry["manifest_sha256"]:
        raise ValueError("environment manifest binding differs")
    return json.loads(raw, object_pairs_hook=_unique), "pinned_transport_zip_not_fresh_image_acceptance"


def release_version(value, package_version):
    match = re.fullmatch(r"REL-" + re.escape(package_version) + r"-(\d{8})\.([1-9]\d*)", value)
    if not match:
        raise ValueError("release version must be REL-<package version>-YYYYMMDD.<revision>")
    from datetime import datetime
    datetime.strptime(match[1], "%Y%m%d")
    return tuple(map(int, package_version.split("."))), int(match[1]), int(match[2])


def wheel_contract(wheel):
    """Inspect metadata only, without importing/installing the wheel."""
    from email.parser import BytesParser
    with zipfile.ZipFile(plain(wheel)) as archive:
        entries = [i for i in archive.infolist() if i.filename.endswith(".dist-info/METADATA")]
        if len(entries) != 1 or entries[0].file_size > 1024 * 1024:
            raise ValueError("one bounded wheel METADATA required")
        metadata = BytesParser().parsebytes(archive.read(entries[0]))
    for field in ("Name", "Version", "Requires-Python"):
        if len(metadata.get_all(field, [])) != 1:
            raise ValueError("missing/duplicate wheel " + field)
    if metadata["Name"] != "dsnnml":
        raise ValueError("wheel project identity differs")
    return dict(version=metadata["Version"], requires_python=metadata["Requires-Python"],
                requires_dist=sorted(metadata.get_all("Requires-Dist", [])),
                extras=sorted(metadata.get_all("Provides-Extra", [])))


def verify_wheel_reuse(baseline, wheel, version):
    wheels = list((Path(baseline) / "wheel").glob("*.whl"))
    if len(wheels) != 1:
        raise ValueError("one baseline wheel required")
    before, after = wheel_contract(wheels[0]), wheel_contract(wheel)
    if after.pop("version") != version:
        raise ValueError("wheel software version differs")
    before.pop("version")
    if before != after:
        raise ValueError("wheel runtime dependency declarations changed; review environment")
    return digest_json(after)


def check(source, baseline, environment, catalog, catalog_pin, version, config=None):
    registry = read_json(bound(catalog, catalog_pin))
    if registry.get("schema_version") != "1.0" or registry.get("production_approved") is not False:
        raise ValueError("unsupported version registry")
    env_entry, previous = registry["environment"], registry["release"]
    if not re.fullmatch(r"ENV-PY38-LINUX-AMD64-\d{8}\.[1-9]\d*", env_entry["delivery_version"]):
        raise ValueError("unsupported environment version")
    runtime, verification = environment_metadata(environment, env_entry)
    old = verify_package(baseline, previous["manifest_sha256"], "dsnnml_release")
    images = {k: v["image_id"] for k, v in runtime["images"].items()}
    if (runtime.get("python") != "3.8.20" or runtime.get("platform") != "linux/amd64"
            or runtime.get("kind") != "dsnnml_environment" or set(images) != {"cpu", "gpu"}
            or runtime.get("production_approved") is not False
            or env_entry["python"] != runtime["python"] or env_entry["platform"] != runtime["platform"]
            or images != env_entry["image_ids"]
            or old.get("environment_images") != images
            or old.get("environment_sha256") != env_entry["manifest_sha256"]
            or previous["requires_environment_version"] != env_entry["delivery_version"]
            or previous["requires_environment_manifest_sha256"] != env_entry["manifest_sha256"]
            or previous["source_commit"] != old.get("source_commit")):
        raise ValueError("baseline/environment/version binding differs")
    before, after = source_contract(Path(baseline) / "source"), source_contract(source)
    if "delivery_identity" in old and any(old["delivery_identity"].get(k) != value for k, value in (
            ("environment_version", env_entry["delivery_version"]),
            ("release_version", previous["delivery_version"]))):
        raise ValueError("registry disagrees with embedded baseline versions")
    if any(old["files"].get("source/" + name) != value for name, value in before["snapshot"].items()):
        raise ValueError("baseline source changed after verification")
    if previous["package_version"] != before["package_version"]:
        raise ValueError("baseline software version differs")
    new_key = release_version(version, after["package_version"])
    old_key = release_version(previous["delivery_version"], before["package_version"])
    if new_key <= old_key or new_key[1:] <= old_key[1:]:
        raise ValueError("new release needs a newer independent version; no reuse or downgrade")
    differences = []
    a, b = before["contract"]["runtime_inputs"], after["contract"]["runtime_inputs"]
    differences.extend("runtime_input:" + n for n in sorted(set(a) | set(b)) if a.get(n) != b.get(n))
    for name in ("import_roots", "dynamic_native_process_calls", "native_payloads"):
        if before["contract"][name] != after["contract"][name]:
            differences.append(name)
    if config is not None:
        expected = dict(cpu=config["cpu"]["manifest_sha256"], cuda=config["cuda"]["manifest_sha256"],
                        cuda_lock=config["cuda"]["lock_sha256"])
        if runtime.get("base") != config["python_base"]:
            differences.append("base_image_identity")
        if runtime.get("dependency_inputs") != expected:
            differences.append("dependency_artifact_identity")
    return dict(schema_version="1.0", kind="environment_reuse_decision",
                reusable=not differences, decision="reuse" if not differences else "review_required",
                differences=differences, environment_version=env_entry["delivery_version"],
                environment_sha256=env_entry["manifest_sha256"], environment_images=images,
                release_version=version, package_version=after["package_version"],
                baseline_release_version=previous["delivery_version"],
                baseline_release_sha256=previous["manifest_sha256"], catalog_sha256=catalog_pin,
                contract_sha256=after["fingerprint"], source_snapshot_sha256=after["source_snapshot_sha256"],
                runtime_inputs=after["contract"]["runtime_inputs"],
                environment_verification=verification, preparation_config_checked=config is not None,
                scope="declared_runtime_inputs_and_static_change_guard",
                offline_application_acceptance_required=True, production_approved=False,
                limitation="Static inspection cannot prove arbitrary dynamic/native requirements; review code and run offline acceptance.")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("source", "baseline-release", "environment", "catalog", "catalog-sha256", "release-version"):
        parser.add_argument("--" + name, required=True)
    args = parser.parse_args(argv)
    try:
        result = check(args.source, args.baseline_release, args.environment, args.catalog,
                       args.catalog_sha256, args.release_version)
        code = 0 if result["reusable"] else 2
    except (ValueError, KeyError, TypeError, OSError, SyntaxError, zipfile.BadZipFile) as error:
        result, code = dict(reusable=False, decision="invalid_input", error=str(error)), 1
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return code


if __name__ == "__main__":
    raise SystemExit(main())
