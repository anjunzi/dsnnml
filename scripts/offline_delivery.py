"""Offline delivery CLI. Immutable inputs, fresh outputs, no implicit training/pull.

Preparation hashes inputs; it does not confer runtime or production qualification.
"""
import argparse
import hashlib
import json
import re
import shutil
import stat
import subprocess
import tarfile
import xml.etree.ElementTree as ET
import zipfile
from pathlib import Path, PurePosixPath

from scripts.build_release_bundle import (
    build_bundle,
    collect_files,
    sensitive,
    validate_output_path,
    validate_source_root,
)
from scripts.verify_wheelhouse_bootstrap import _profiles


def sha(path):
    value = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            value.update(chunk)
    return value.hexdigest()


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write(path, value):
    with Path(path).open("x", encoding="utf-8", newline="\n") as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n")


def plain(path):
    path = Path(path).absolute()
    for part in [path] + list(path.parents):
        if part.exists() and (part.is_symlink() or getattr(part.stat(), "st_file_attributes", 0) & 1024):
            raise ValueError("symlink/reparse point refused: " + str(part))
    if not path.is_file():
        raise ValueError("missing regular file: " + str(path))
    return path


def bound(path, expected):
    if not isinstance(expected, str) or not re.fullmatch(r"[0-9a-f]{64}", expected):
        raise ValueError("expected SHA256 must be 64 lowercase hex digits")
    path = plain(path)
    if sha(path) != expected:
        raise ValueError("SHA256 mismatch: " + str(path))
    return path


def safe_name(name):
    if (not isinstance(name, str) or not name or "\\" in name or ":" in name
            or PurePosixPath(name).is_absolute() or any(p in {".", "..", ""} for p in name.split("/"))):
        raise ValueError("unsafe archive/file path")
    return name


def inventory(root):
    result = {}
    for path in sorted(Path(root).rglob("*")):
        if path.is_symlink() or getattr(path.stat(), "st_file_attributes", 0) & 1024:
            raise ValueError("symlink/reparse point in input tree")
        if path.is_file():
            result[path.relative_to(root).as_posix()] = sha(path)
    return result


def git_identity(root):
    def git(*args):
        return subprocess.check_output(["git", "-c", "safe.directory=" + root.as_posix(), *args],
            cwd=str(root), stderr=subprocess.DEVNULL, timeout=30).decode("utf-8").strip()
    try:
        if Path(git("rev-parse", "--show-toplevel")).resolve() != root:
            raise ValueError("not repository root")
        return dict(commit=git("rev-parse", "HEAD"), clean=not bool(git("status", "--porcelain")))
    except (OSError, ValueError, subprocess.SubprocessError):
        return dict(commit=None, clean=False)


def sample_payload(archive):
    with zipfile.ZipFile(archive) as stream:
        entries = stream.infolist()
        if len({e.filename.casefold() for e in entries}) != len(entries):
            raise ValueError("duplicate sample path")
        if sum(e.file_size for e in entries) > 512 * 1024 * 1024:
            raise ValueError("sample delivery exceeds 512 MiB bound")
        payload = {}
        for entry in entries:
            name = safe_name(entry.filename)
            if entry.is_dir() or stat.S_ISLNK(entry.external_attr >> 16):
                raise ValueError("sample delivery requires regular files")
            if name not in {"README.txt", "delivery-manifest.json"} and not name.startswith(("data/", "models/")):
                raise ValueError("unexpected sample delivery path")
            if sensitive(PurePosixPath(name)):
                raise ValueError("runtime/secret file in sample delivery")
            payload[name] = stream.read(entry)
    manifest = json.loads(payload["delivery-manifest.json"].decode("utf-8"))
    records = manifest["files"]
    names = [safe_name(row["path"]) for row in records]
    if not manifest.get("complete") or not manifest.get("synthetic") or len(names) != len(set(names)):
        raise ValueError("incomplete/duplicate sample manifest")
    if set(names) != set(payload) - {"delivery-manifest.json"}:
        raise ValueError("sample file set differs")
    for row in records:
        raw = payload[row["path"]]
        if len(raw) != row["size"] or hashlib.sha256(raw).hexdigest() != row["sha256"]:
            raise ValueError("sample payload digest differs")
    if not manifest["models"]:
        raise ValueError("sample delivery has no models")
    for model in manifest["models"]:
        if model["model"] not in payload or model["card"] not in payload or model.get("run_identity_reusable") is not False:
            raise ValueError("sample model/card or non-reusable Run identity missing")
    return payload, dict(models=len(manifest["models"]), run_identity_reusable=False,
                        producer=manifest.get("implementation"), generated_by_this_build=False)


def runtime_features(config):
    features = config["cpu"].get("features", ["grpc", "optuna"])
    if features not in (["grpc", "optuna"], ["grpc", "optuna", "s3"]):
        raise ValueError("unsupported offline delivery profile")
    return features


def config_inputs(config, source):
    if set(config) != {"schema_version", "python_base", "cpu", "cuda", "samples"} or config["schema_version"] != "1.0":
        raise ValueError("unsupported delivery configuration")
    cudnn_version = config["cuda"].get("cudnn_version")
    if type(cudnn_version) is not int or not 0 < cudnn_version <= 99999999:
        raise ValueError("cuda.cudnn_version requires a reviewed positive integer runtime version (1..99999999)")
    base = config["python_base"]
    if set(base) != {"reference", "image_id"} or not re.fullmatch(r"sha256:[0-9a-f]{64}", base["image_id"]):
        raise ValueError("base image identity required")
    if not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9._/:@-]*", base["reference"]):
        raise ValueError("invalid base reference")
    cpu = Path(config["cpu"]["directory"])
    cuda = Path(config["cuda"]["directory"])
    cpu_manifest = bound(cpu / "wheelhouse-manifest.json", config["cpu"]["manifest_sha256"])
    cuda_manifest = bound(cuda / "verification.json", config["cuda"]["manifest_sha256"])
    cuda_lock = bound(cuda / "requirements-cuda.lock", config["cuda"]["lock_sha256"])
    samples = bound(config["samples"]["archive"], config["samples"]["sha256"])
    cm, gm = read(cpu_manifest), read(cuda_manifest)
    if cm.get("complete") is not True or cm.get("target", {}).get("python_version") != "3.8.20":
        raise ValueError("CPU inputs require complete Python3.8.20 manifest")
    if gm.get("passed") is not True or gm.get("dependency_closure") is not True or gm.get("python") != "3.8.20":
        raise ValueError("CUDA inputs require closed Python3.8.20 manifest")
    lock = Path(source) / "deployment/docker/requirements-service-py38.lock"
    pins = _profiles["read_exact_pins"](lock)
    if len(pins) != 43:
        raise ValueError("base lock must retain the 43 runtime pins")
    pins.update(pip="25.0.1", setuptools="75.3.2", wheel="0.45.1", torch="2.4.1+cpu")
    features = runtime_features(config)
    if "s3" in features and (cm.get("schema_version") != _profiles["manifest_version"](features)
                             or cm.get("inputs", {}).get("features") != features):
        raise ValueError("S3 delivery requires the explicit 3.2 profile")
    _, feature_locks = _profiles["profile_locks"](lock, features)
    pins = _profiles["extend_with_profiles"](pins, feature_locks)
    cpu_pins = {row["distribution"]: row["version"] for row in cm["files"]}
    if cpu_pins != pins or len(cpu_pins) != len(cm["files"]) or cm["file_count"] != len(pins):
        raise ValueError("CPU distribution/version conflicts with locked " + "+".join(features) + " profile")
    gpu_pins = {}
    for line in cuda_lock.read_text(encoding="utf-8").splitlines():
        if not line.strip() or line.lstrip().startswith("#"):
            continue
        match = re.fullmatch(r"([a-z0-9-]+)==([A-Za-z0-9.!+_-]+) --hash=sha256:([0-9a-f]{64})", line)
        if not match or match[1] in gpu_pins:
            raise ValueError("CUDA lock requires unique exact hashed pins")
        gpu_pins[match[1]] = (match[2], match[3])
    recorded = {r["distribution"]: (r["version"], r["sha256"]) for r in gm["source_records"]}
    if recorded != gpu_pins or len(recorded) != len(gm["source_records"]) or gpu_pins.get("torch", (None,))[0] != "2.4.1+cu121":
        raise ValueError("CUDA records conflict with locked versions/hashes")
    wheels = {}
    for kind, folder, rows in (("cpu", cpu, cm["files"]), ("cuda", cuda / "files", gm["source_records"])):
        expected = set()
        for row in rows:
            name = safe_name(row["filename"])
            if "/" in name or not name.endswith(".whl") or name in expected:
                raise ValueError("invalid/duplicate wheel filename")
            expected.add(name)
            path = bound(folder / name, row["sha256"][7:] if row["sha256"].startswith("sha256:") else row["sha256"])
            if kind == "cpu" and path.stat().st_size != row["size_bytes"]:
                raise ValueError("wheel size mismatch")
            wheels[kind + "/" + name] = sha(path)
        actual = {p.name for p in folder.iterdir()}
        if kind == "cpu":
            actual.discard("wheelhouse-manifest.json")
        if actual != expected:
            raise ValueError("missing/unexpected wheel entries")
    return wheels, samples


def prepare(root, config_path, config_sha256, output, allow_uncommitted=False):
    root, output = validate_source_root(root), Path(output).absolute()
    validate_output_path(root, output)
    if output.exists():
        raise ValueError("output already exists; use a fresh directory")
    config = read(bound(config_path, config_sha256))
    wheels, samples = config_inputs(config, root)
    payload, sample_record = sample_payload(samples)
    source = git_identity(root)
    if not source["clean"] and not allow_uncommitted:
        raise ValueError("clean committed source required; development preparation needs --allow-uncommitted")
    paths = collect_files(root)
    for path in paths:
        plain(path)
        if sensitive(path.relative_to(root)):
            raise ValueError("sensitive/runtime file in source allowlist: " + path.relative_to(root).as_posix())
    output.mkdir(parents=True, exist_ok=False)
    before = {p.relative_to(root).as_posix(): sha(p) for p in paths}
    source["archive"] = build_bundle(root, output / "source.zip")
    context = output / "context"
    context.mkdir()
    for path in paths:
        target = context / path.relative_to(root)
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(path, target)
    for name, raw in payload.items():
        target = context / "sample_delivery" / name
        target.parent.mkdir(parents=True, exist_ok=True)
        with target.open("xb") as stream:
            stream.write(raw)
    if before != {p.relative_to(root).as_posix(): sha(p) for p in collect_files(root)}:
        raise ValueError("source changed during preparation")
    if git_identity(root) != {k: source[k] for k in ("commit", "clean")}:
        raise ValueError("Git identity changed during preparation")
    shutil.copyfile(samples, output / "sample-delivery.zip")
    write(context / "delivery-source-manifest.json", dict(files=inventory(context),
        source_commit=source["commit"], sample_sha256=config["samples"]["sha256"], production_approved=False))
    plan = dict(schema_version="1.0", kind="offline_delivery_preparation", source=source,
                config=config, config_sha256=config_sha256, context_sha256=inventory(context),
                wheel_sha256=wheels, samples=sample_record, source_files_sha256=before,
                production_approved=False, runtime_accepted=False, fmu_deferred=True)
    write(output / "plan.json", plan)
    return dict(output=str(output), plan_sha256=sha(output / "plan.json"), prepared=True,
                source_clean=source["clean"], runtime_accepted=False)


def verify(delivery, expected):
    delivery = Path(delivery).absolute()
    plan = read(bound(delivery / "plan.json", expected))
    if plan["schema_version"] != "1.0" or plan["kind"] != "offline_delivery_preparation":
        raise ValueError("unsupported preparation plan")
    if inventory(delivery / "context") != plan["context_sha256"]:
        raise ValueError("prepared context changed")
    bound(delivery / "source.zip", plan["source"]["archive"]["sha256"][7:])
    bound(delivery / "sample-delivery.zip", plan["config"]["samples"]["sha256"])
    wheels, _ = config_inputs(plan["config"], delivery / "context")
    if wheels != plan["wheel_sha256"]:
        raise ValueError("dependency identity changed")
    return plan


def docker_info(reference, missing_ok=False):
    result = subprocess.run(["docker", "image", "inspect", reference], capture_output=True, text=True, timeout=30)
    if result.returncode:
        if missing_ok and ("No such image" in result.stderr or "No such object" in result.stderr):
            return None
        raise RuntimeError("Docker image inspection failed: " + reference)
    return json.loads(result.stdout)[0]


def run_logged(command, folder, name, timeout=1800):
    write(folder / (name + "-command.json"), command)
    with (folder / (name + ".stdout.log")).open("xb") as out, (folder / (name + ".stderr.log")).open("xb") as err:
        result = subprocess.run(command, stdout=out, stderr=err, timeout=timeout)
    if result.returncode:
        raise RuntimeError(name + " failed; logs and partial outputs retained")


def build(delivery, expected, dry_run=False):
    delivery = Path(delivery).absolute()
    plan = verify(delivery, expected)
    context, config = delivery / "context", plan["config"]
    tags = {kind: "dsnnml-local:delivery-" + expected[:16] + "-" + kind for kind in ("cpu", "gpu")}
    labels = ["--label", "io.dsnnml.delivery.plan-sha256=" + expected,
              "--label", "org.opencontainers.image.revision=" + str(plan["source"]["commit"])]
    common = ["docker", "build", "--network=none", "--pull=false", "--platform=linux/amd64", "--progress=plain"]
    commands = [common + labels + ["--build-context", "wheelhouse=" + config["cpu"]["directory"],
        "--build-arg", "PYTHON_BASE_IMAGE=" + config["python_base"]["reference"],
        "--build-arg", "WHEELHOUSE_MANIFEST_SHA256=sha256:" + config["cpu"]["manifest_sha256"],
        "--build-arg", "WHEELHOUSE_FEATURES=" + " ".join(runtime_features(config)), "-f", str(context / "deployment/docker/Dockerfile.offline"),
        "-t", tags["cpu"], str(context)],
        common + labels + ["--build-context", "cuda=" + config["cuda"]["directory"],
        "--build-arg", "DSNNML_CPU_IMAGE=" + tags["cpu"],
        "--build-arg", "CUDA_MANIFEST_SHA256=" + config["cuda"]["manifest_sha256"],
        "--build-arg", "CUDA_LOCK_SHA256=" + config["cuda"]["lock_sha256"],
        "--build-arg", "CUDNN_VERSION=" + str(config["cuda"]["cudnn_version"]),
        "-f", str(context / "deployment/docker/Dockerfile.gpu.offline"), "-t", tags["gpu"], str(context)]]
    if dry_run:
        return dict(executed=False, commands=commands, tags=tags, production_approved=False)
    if not plan["source"]["clean"] or not plan["source"]["commit"]:
        raise ValueError("build requires clean committed source; no development qualification")
    base = docker_info(config["python_base"]["reference"])
    if base["Id"] != config["python_base"]["image_id"] or base["Os"] != "linux" or base["Architecture"] != "amd64":
        raise ValueError("Python base image differs from approved linux/amd64 identity")
    for tag in tags.values():
        if docker_info(tag, missing_ok=True) is not None:
            raise ValueError("candidate image already exists; refusing overwrite")
    folder = delivery / "build"
    folder.mkdir(exist_ok=False)
    images = {}
    for kind, command in zip(("cpu", "gpu"), commands):
        verify(delivery, expected)
        if kind == "gpu" and docker_info(tags["cpu"])["Id"] != images["cpu"]["image_id"]:
            raise ValueError("new CPU parent image changed")
        run_logged(command, folder, kind)
        info = docker_info(tags[kind])
        if info["Os"] != "linux" or info["Architecture"] != "amd64" or info["Config"]["Labels"].get("io.dsnnml.delivery.plan-sha256") != expected:
            raise ValueError("built image identity/labels differ")
        # Full source/docs/protocol bytes and installed package have separate
        # contracts; use the existing .py/.json/.txt installed payload scope.
        run_logged(["docker", "run", "--rm", "--pull=never", "--network=none", "--read-only", "--cap-drop=ALL",
            "--security-opt=no-new-privileges:true", "--pids-limit=128", "--cpus=2", "--memory=3g", "--entrypoint=python",
            info["Id"], "-I", "-B", "/opt/dsnnml/scripts/offline_delivery_identity.py",
            "--manifest-sha256", plan["context_sha256"]["delivery-source-manifest.json"],
            "--torch-version", "2.4.1+cpu" if kind == "cpu" else "2.4.1+cu121"], folder, kind + "-identity", 120)
        images[kind] = dict(tag=tags[kind], image_id=info["Id"], source_bytes_verified=True)
    verify(delivery, expected)
    if docker_info(config["python_base"]["reference"])["Id"] != base["Id"]:
        raise ValueError("Python base image changed during build")
    result = dict(plan_sha256=expected, images=images, source_commit=plan["source"]["commit"],
                  build_network="none", runtime_accepted=False, production_approved=False)
    write(folder / "result.json", result)
    return result


def verify_export(package, expected):
    from scripts.offline_delivery_archive import verify_archive
    package = Path(package).absolute()
    manifest = read(bound(package / "delivery.json", expected))
    if manifest["schema_version"] != "1.0":
        raise ValueError("unsupported delivery manifest")
    names = set(inventory(package))
    if names - {"delivery.json", "SHA256SUMS"} != set(manifest["files"]):
        raise ValueError("unexpected/missing delivery package files")
    for name, digest in manifest["files"].items():
        bound(package / safe_name(name), digest)
    if manifest["archive"] not in manifest["files"]:
        raise ValueError("archive missing from delivery manifest")
    result = verify_archive(package / safe_name(manifest["archive"]), manifest["images"])
    return dict(archive_verified=True, **result, runtime_accepted=manifest.get("runtime_accepted") is True,
                production_approved=False)


def import_delivery(package, expected, output):
    package, output = Path(package).absolute(), Path(output).absolute()
    if output.resolve() == package.resolve() or package.resolve() in output.resolve().parents:
        raise ValueError("import receipts must be outside sealed package")
    verify_export(package, expected)
    manifest = read(package / "delivery.json")
    for entry in manifest["images"].values():
        existing = docker_info(entry["tag"], missing_ok=True)
        if existing is not None and existing["Id"] != entry["image_id"]:
            raise ValueError("existing image tag conflict; refusing overwrite")
    output.mkdir(parents=True, exist_ok=False)
    run_logged(["docker", "image", "load", "--input", str(package / manifest["archive"])], output, "load", 600)
    for entry in manifest["images"].values():
        if docker_info(entry["tag"])["Id"] != entry["image_id"]:
            raise ValueError("imported image identity differs")
    for name, digest in manifest["files"].items():
        bound(package / safe_name(name), digest)
    result = dict(imported=True, images=manifest["images"], manifest_sha256=expected,
                  services_started=False, target_environment_accepted=False, production_approved=False)
    write(output / "result.json", result)
    return result


def runtime_receipts(plan, built, receipts):
    from scripts.run_offline_image_acceptance import GPU, GRPC, stop_selections
    required = {("cpu", "grpc"), ("gpu", "grpc"), ("cpu", "cpu-stop"),
                ("gpu", "gpu-stop"), ("gpu", "gpu"), ("cpu", "linux-fence")}
    identities = {v["image_id"]: k for k, v in built["images"].items()}
    application = {n[7:]: h for n, h in plan["source_files_sha256"].items() if n.startswith("dsnnml/")}
    tests = {n: h for n, h in plan["source_files_sha256"].items() if n.startswith("tests/")}
    selections = {"grpc": GRPC, "gpu": GPU, "cpu-stop": stop_selections("cpu"),
                  "gpu-stop": stop_selections("cuda:0"), "linux-fence": ["tests/service/test_restart_stop_fence_api.py"]}
    accepted = {}
    for receipt in receipts:
        receipt = plain(receipt)
        value, folder = read(receipt), receipt.parent
        kind = identities.get(value.get("image_id"))
        key = kind, value.get("suite")
        if key not in required or key in accepted:
            raise ValueError("runtime receipt image/suite differs or is duplicated")
        runtime = read(plain(folder / "runtime.json"))
        harness = read(plain(folder / "harness-sha256.json"))
        image = read(plain(folder / "image.json"))
        counts = dict(tests=0, failures=0, errors=0, skipped=0)
        for suite in ET.parse(plain(folder / "junit.xml")).iter("testsuite"):
            for name in counts:
                counts[name] += int(suite.get(name, 0))
        if (value.get("passed") is not True or value.get("counts") != counts or counts["tests"] <= 0
                or any(counts[n] for n in ("failures", "errors", "skipped"))
                or value.get("application_unchanged") is not True or value.get("harness_unchanged") is not True
                or runtime.get("exit_code") != 0 or runtime.get("unchanged") is not True
                or runtime.get("application_sha256") != application or runtime.get("network") != "none"
                or runtime.get("selected") != selections[key[1]] or image.get("id") != value["image_id"]
                or {n:h for n,h in harness.items() if n.startswith("tests/")} != tests
                or harness.get("run.py") != plan["source_files_sha256"]["scripts/run_offline_image_acceptance.py"]):
            raise ValueError("runtime receipt does not bind passing execution to this source/image/test selection")
        accepted[key] = dict(path=str(receipt), sha256=sha(receipt), counts=counts)
    if set(accepted) != required:
        raise ValueError("matching runtime receipts required for CPU/GPU grpc, stop, GPU recovery and Linux fence")
    return accepted


def export_delivery(delivery, expected, output, receipts):
    from scripts.offline_delivery_archive import verify_archive
    delivery, output = Path(delivery).absolute(), Path(output).absolute()
    plan = verify(delivery, expected)
    built = read(plain(delivery / "build/result.json"))
    if built["plan_sha256"] != expected:
        raise ValueError("build receipt refers to another plan")
    accepted = runtime_receipts(plan, built, receipts)
    if not plan["source"]["clean"] or built["source_commit"] != plan["source"]["commit"]:
        raise ValueError("export requires matching committed source")
    for entry in built["images"].values():
        info = docker_info(entry["tag"])
        if info["Id"] != entry["image_id"] or info["Config"]["Labels"].get("io.dsnnml.delivery.plan-sha256") != expected:
            raise ValueError("export image identity/plan differs")
    output.mkdir(parents=True, exist_ok=False)
    # Logs stay in preparation, not in the user-facing payload.
    run_logged(["docker", "image", "save", "--output", str(output / "images.tar")]
               + [built["images"][kind]["tag"] for kind in ("cpu", "gpu")], delivery / "build", "export", 600)
    proof = verify_archive(output / "images.tar", built["images"])
    for name in ("source.zip", "sample-delivery.zip", "plan.json"):
        shutil.copyfile(delivery / name, output / name)
    shutil.copyfile(delivery / "build/result.json", output / "build-result.json")
    guide = delivery / "context/deployment/docker/OFFLINE_DELIVERY.md"
    shutil.copyfile(guide, output / "OFFLINE_DELIVERY.md")
    for (kind, suite), record in accepted.items():
        source = Path(record["path"]).parent
        target = output / "evidence" / (kind + "-" + suite)
        target.mkdir(parents=True)
        for name in ("verification.json", "runtime.json", "harness-sha256.json", "junit.xml", "image.json", "command.json"):
            shutil.copyfile(plain(source / name), target / name)
        bound(target / "verification.json", record["sha256"])
    # Recheck mutable input evidence before sealing; no silently changed results.
    if runtime_receipts(plan, built, receipts) != accepted:
        raise ValueError("runtime receipts changed while exporting")
    verify(delivery, expected)
    result = dict(schema_version="1.0", archive="images.tar", images=built["images"], plan_sha256=expected,
        source_commit=plan["source"]["commit"], files=inventory(output), archive_proof=proof,
        runtime_accepted=True, acceptance_scope="local_service_continuity_v1_not_full_release",
        target_environment_accepted=False, production_approved=False, python="3.8.20", fmu_deferred=True)
    write(output / "delivery.json", result)
    with (output / "SHA256SUMS").open("x", encoding="utf-8", newline="\n") as stream:
        for name, digest in sorted({**result["files"], "delivery.json":sha(output / "delivery.json")}.items()):
            stream.write(digest + "  " + name + "\n")
    return dict(exported=True, output=str(output), manifest_sha256=sha(output / "delivery.json"),
                archive_sha256=result["files"]["images.tar"], production_approved=False)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("prepare")
    p.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1])
    p.add_argument("--config", type=Path, required=True)
    p.add_argument("--config-sha256", required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--allow-uncommitted", action="store_true")
    p = sub.add_parser("export")
    p.add_argument("--delivery", type=Path, required=True)
    p.add_argument("--plan-sha256", required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--receipt", type=Path, action="append", default=[])
    p = sub.add_parser("verify")
    p.add_argument("--delivery", type=Path, required=True)
    p.add_argument("--plan-sha256", required=True)
    p = sub.add_parser("build")
    p.add_argument("--delivery", type=Path, required=True)
    p.add_argument("--plan-sha256", required=True)
    p.add_argument("--dry-run", action="store_true")
    p = sub.add_parser("verify-export")
    p.add_argument("--package", type=Path, required=True)
    p.add_argument("--manifest-sha256", required=True)
    p = sub.add_parser("import")
    p.add_argument("--package", type=Path, required=True)
    p.add_argument("--manifest-sha256", required=True)
    p.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    try:
        if args.command == "prepare":
            result = prepare(args.root, args.config, args.config_sha256, args.output, args.allow_uncommitted)
        elif args.command == "verify":
            verify(args.delivery, args.plan_sha256)
            result = dict(inputs_verified=True, runtime_accepted=False, production_approved=False)
        elif args.command == "build":
            result = build(args.delivery, args.plan_sha256, args.dry_run)
        elif args.command == "verify-export":
            result = verify_export(args.package, args.manifest_sha256)
        elif args.command == "import":
            result = import_delivery(args.package, args.manifest_sha256, args.output)
        else:
            result = export_delivery(args.delivery, args.plan_sha256, args.output, args.receipt)
        print(json.dumps(result, ensure_ascii=False))
        return 0
    except (ValueError, OSError, KeyError, TypeError, RuntimeError, subprocess.SubprocessError,
            zipfile.BadZipFile, tarfile.TarError, ET.ParseError) as error:
        print(json.dumps(dict(error=str(error), passed=False), ensure_ascii=False))
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
