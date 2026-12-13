"""Create two independently pinned offline packages. Never deploy a service."""

import argparse
import json
import re
import shutil
import zipfile
from datetime import datetime
from pathlib import Path

from scripts import offline_delivery as old
from scripts.audit_wheel_identity import audit
from scripts.environment_reuse import check as check_reuse
from scripts.environment_reuse import (
    digest_json,
    read_json,
    source_contract,
    verify_wheel_reuse,
    wheel_contract,
)
from scripts.environment_reuse import release_version as release_key
from scripts.split_delivery_verify import (
    checksum_text,
    inventory,
    verify_environment,
    verify_package,
)


def seal(folder, kind, **metadata):
    name = "environment-manifest.json" if kind == "dsnnml_environment" else "release-manifest.json"
    files = inventory(folder)
    if name in files or "SHA256SUMS" in files:
        raise ValueError("already sealed package")
    value = dict(
        schema_version="1.0",
        kind=kind,
        python="3.8.20",
        platform="linux/amd64",
        production_approved=False,
        fmu_deferred=True,
        files=files,
        **metadata,
    )
    old.write(folder / name, value)
    pin = old.sha(folder / name)
    with (folder / "SHA256SUMS").open("xb") as stream:
        stream.write(checksum_text(dict(files, **{name: pin})).encode("utf-8"))
    verify_package(folder, pin, kind)
    return dict(
        directory=str(folder),
        manifest_sha256=pin,
        checksum_table_sha256=old.sha(folder / "SHA256SUMS"),
    )


def fresh(path):
    path = Path(path).absolute()
    if path.exists():
        raise ValueError("output exists; use a fresh directory")
    for parent in path.parents:
        if parent.is_symlink() or (
            parent.exists() and getattr(parent.stat(), "st_file_attributes", 0) & 1024
        ):
            raise ValueError("linked output parent")
    path.mkdir(parents=True, exist_ok=False)
    return path


def environment_key(version):
    match = re.fullmatch(r"ENV-PY38-LINUX-AMD64-(\d{8})\.([1-9]\d*)", version)
    if not match:
        raise ValueError("unsupported environment version")
    return datetime.strptime(match[1], "%Y%m%d"), int(match[2])


def environment(records, output, *, preparation=None, plan_pin=None, environment_version=None):
    records = Path(records).resolve()
    binding = {}
    if any(x is not None for x in (preparation, plan_pin, environment_version)):
        if not all((preparation, plan_pin, environment_version)):
            raise ValueError("new environment needs preparation, plan pin and environment version together")
        environment_key(environment_version)
        plan = old.verify(preparation, plan_pin)
        if plan["source"]["clean"] is not True or not plan["source"]["commit"]:
            raise ValueError("clean committed preparation required")
        if (old.read(records / "config.json") != plan["config"]
                or old.read(records / "verification-source.json") != plan["context_sha256"]):
            raise ValueError("runtime inputs differ from preparation")
        binding = dict(environment_version=environment_version, plan_sha256=plan_pin,
                       contract_sha256=source_contract(Path(preparation) / "context")["fingerprint"])
    images = old.read(records / "images.json")
    if set(images) != {"cpu", "gpu"}:
        raise ValueError("two runtime identities required")
    for variant, item in images.items():
        current = old.docker_info(item["tag"])
        if (
            current["Id"] != item["image_id"]
            or current["Architecture"] != "amd64"
            or current["Os"] != "linux"
        ):
            raise ValueError("runtime identity changed")
        if binding:
            labels = current["Config"].get("Labels") or {}
            if (labels.get("io.dsnnml.delivery.plan-sha256") != plan_pin
                    or labels.get("io.dsnnml.delivery.variant") != variant
                    or labels.get("io.dsnnml.delivery.environment") != environment_version):
                raise ValueError("runtime image built for another plan, variant or version")
    folder = fresh(output)
    old.run_logged(
        [
            "docker",
            "save",
            "--output",
            str(folder / "images.tar"),
            images["cpu"]["tag"],
            images["gpu"]["tag"],
        ],
        records,
        "export-environment",
        1800,
    )
    for variant in ("cpu", "gpu"):
        for suffix, field in (("ref", "tag"), ("id", "image_id")):
            (folder / ("image-" + variant + "." + suffix)).write_bytes(
                (images[variant][field] + "\n").encode()
            )
        shutil.copyfile(
            records / ("identity-" + variant + ".stdout.log"),
            folder / ("dependencies-" + variant + ".json"),
        )
    config = old.read(records / "config.json")
    shutil.copyfile(
        Path(config["cpu"]["directory"]) / "wheelhouse-manifest.json",
        folder / "cpu-wheelhouse-manifest.json",
    )
    shutil.copyfile(
        Path(config["cuda"]["directory"]) / "verification.json", folder / "cuda-verification.json"
    )
    shutil.copyfile(
        Path(config["cuda"]["directory"]) / "requirements-cuda.lock",
        folder / "requirements-cuda.lock",
    )
    result = seal(
        folder,
        "dsnnml_environment",
        images=images,
        base=config["python_base"],
        dependency_inputs={
            "cpu": config["cpu"]["manifest_sha256"],
            "cuda": config["cuda"]["manifest_sha256"],
            "cuda_lock": config["cuda"]["lock_sha256"],
        },
        source_verification_sha256=old.sha(records / "verification-source.json"),
        **binding,
    )
    verify_environment(folder, result["manifest_sha256"])
    return result


def new_pair(preparation, plan, plan_pin, env, env_pin, env_version, catalog, catalog_pin, version):
    registry = read_json(old.bound(catalog, catalog_pin))
    if registry.get("schema_version") != "1.0" or registry.get("production_approved") is not False:
        raise ValueError("unsupported version registry")
    previous = registry["environment"]
    if (environment_key(env_version) <= environment_key(previous["delivery_version"])
            or previous["manifest_sha256"] == env_pin):
        raise ValueError("new environment binding differs or is not newer")
    runtime = verify_environment(env, env_pin)
    config = plan["config"]
    expected = dict(cpu=config["cpu"]["manifest_sha256"], cuda=config["cuda"]["manifest_sha256"],
                    cuda_lock=config["cuda"]["lock_sha256"])
    if (runtime.get("environment_version") != env_version or runtime.get("plan_sha256") != plan_pin
            or runtime.get("base") != config["python_base"] or runtime.get("dependency_inputs") != expected):
        raise ValueError("new environment binding differs")
    contract = source_contract(preparation / "context")
    if runtime.get("contract_sha256") != contract["fingerprint"]:
        raise ValueError("new environment contract differs")
    prior = registry["release"]
    new = release_key(version, contract["package_version"])
    before = release_key(prior["delivery_version"], prior["package_version"])
    if new <= before or new[1:] <= before[1:]:
        raise ValueError("new release must be newer than previous release")
    return dict(mode="new_environment", package_version=contract["package_version"],
                environment_version=env_version, release_version=version, plan_sha256=plan_pin,
                contract_sha256=contract["fingerprint"], source_snapshot_sha256=contract["source_snapshot_sha256"])


def release(preparation, plan_pin, env, env_pin, output, *, baseline_release=None,
            catalog, catalog_sha256, release_version, new_environment_version=None):
    preparation, env = Path(preparation).resolve(), Path(env).resolve()
    plan = old.verify(preparation, plan_pin)
    if plan["source"]["clean"] is not True:
        raise ValueError("formal release requires clean committed preparation")
    # Refuse changed/unknown runtime requirements before inspecting Docker or
    # creating output. The baseline and version labels are independently pinned.
    if bool(baseline_release) == bool(new_environment_version):
        raise ValueError("choose either a baseline release or a new environment")
    if new_environment_version:
        decision = new_pair(preparation, plan, plan_pin, env, env_pin, new_environment_version,
                            catalog, catalog_sha256, release_version)
    else:
        decision = check_reuse(preparation / "context", baseline_release, env,
                               catalog, catalog_sha256, release_version, plan["config"])
        if not decision["reusable"] or decision["environment_sha256"] != env_pin:
            raise ValueError("environment reuse refused: " + json.dumps(decision["differences"]))
    runtime = old.read(old.bound(env / "environment-manifest.json", env_pin))
    cpu = runtime["images"]["cpu"]
    if old.docker_info(cpu["tag"])["Id"] != cpu["image_id"]:
        raise ValueError("CPU environment tag changed")
    folder = fresh(output)
    shutil.copytree(preparation / "context", folder / "source")
    (folder / "wheel").mkdir()
    # Copy source into a disposable container tmpfs before wheel tooling writes.
    command = [
        "docker",
        "run",
        "--rm",
        "--pull=never",
        "--network=none",
        "--read-only",
        "--cap-drop=ALL",
        "--security-opt=no-new-privileges:true",
        "--tmpfs",
        "/tmp:rw,size=1g,mode=1777",
        "--mount",
        "type=bind,src=" + str(folder / "source") + ",dst=/source,readonly",
        "--mount",
        "type=bind,src=" + str(folder / "wheel") + ",dst=/wheel",
        cpu["image_id"],
        "sh",
        "-ec",
        "mkdir /tmp/src; cp -R /source/. /tmp/src/; cd /tmp/src; python -m pip wheel --no-index --no-build-isolation --no-deps --wheel-dir /wheel .",
    ]
    old.run_logged(command, preparation, "build-application-wheel", 600)
    wheels = list((folder / "wheel").glob("*.whl"))
    if len(wheels) != 1:
        raise ValueError("exactly one application wheel required")
    identity = audit(folder / "source", wheels[0])
    if new_environment_version:
        metadata = wheel_contract(wheels[0])
        if metadata.pop("version") != decision["package_version"]:
            raise ValueError("wheel software version differs")
        decision["wheel_dependency_contract_sha256"] = digest_json(metadata)
    else:
        decision["wheel_dependency_contract_sha256"] = verify_wheel_reuse(
            baseline_release, wheels[0], decision["package_version"])
    if source_contract(folder / "source")["source_snapshot_sha256"] != decision["source_snapshot_sha256"]:
        raise ValueError("source changed after environment reuse decision")
    if new_environment_version:
        if old.inventory(folder / "source") != plan["context_sha256"]:
            raise ValueError("prepared source changed during wheel build")
        delivery_identity = decision
    else:
        old.write(folder / "environment-reuse.json", decision)
        delivery_identity = {k: decision[k] for k in ("environment_version", "release_version", "package_version",
                                                       "baseline_release_sha256", "contract_sha256")}
        delivery_identity["reuse_report_sha256"] = old.sha(folder / "environment-reuse.json")
    old.write(folder / "wheel-identity.json", identity)
    for name in (
        "Dockerfile.application",
        "compose.offline.yaml",
        "compose.offline.gpu.yaml",
        "compose.offline.s3.yaml",
        "offline.env.example",
        "start-offline.sh",
    ):
        shutil.copyfile(folder / "source/deployment/docker" / name, folder / name)
    # No .dockerignore here: only the explicit COPY source/ and wheel/ are used.
    tools = folder / "tools"
    tools.mkdir()
    for name in ("split_delivery_verify.py", "offline_delivery_archive.py"):
        shutil.copyfile(folder / "source/scripts" / name, tools / name)
    shutil.copyfile(folder / "source/deployment/docker/QUICKSTART_OFFLINE.md", folder / "README.md")
    source_pin = old.sha(folder / "source/delivery-source-manifest.json")
    (folder / "source-manifest.sha256").write_bytes((source_pin + "\n").encode())
    return seal(
        folder,
        "dsnnml_release",
        environment_sha256=env_pin,
        environment_images={k: v["image_id"] for k, v in runtime["images"].items()},
        source_commit=plan["source"]["commit"],
        source_manifest_sha256=source_pin,
        wheel_sha256=identity["wheel_sha256"],
        sample_provenance=plan["samples"],
        sample_sha256=plan["config"]["samples"]["sha256"],
        delivery_identity=delivery_identity,
    )


def archive(folder, pin, kind, output):
    folder, output = Path(folder).resolve(), Path(output).absolute()
    verify_package(folder, pin, kind)
    if output.exists() or output == folder or folder in output.parents:
        raise ValueError("archive requires new destination outside package")
    files = inventory(folder)
    with zipfile.ZipFile(
        output,
        "x",
        compression=zipfile.ZIP_STORED if kind == "dsnnml_environment" else zipfile.ZIP_DEFLATED,
        allowZip64=True,
    ) as stream:
        for name in sorted(files):
            path = folder / name
            entry = zipfile.ZipInfo.from_file(path, folder.name + "/" + name)
            # Ubuntu Info-ZIP 6.0 recodes Windows entries even with UTF-8 bit 11.
            # The target is Linux. Stream large image files without buffering them.
            entry.create_system = 3
            entry.external_attr = 0o100644 << 16
            entry.compress_type = stream.compression
            with path.open("rb") as source, stream.open(entry, "w") as target:
                shutil.copyfileobj(source, target, length=1024 * 1024)
    if inventory(folder) != files:
        raise ValueError("package changed during transport archive creation")
    return dict(archive=str(output), sha256=old.sha(output), size=output.stat().st_size)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("environment")
    p.add_argument("--runtime-records", required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--preparation")
    p.add_argument("--plan-sha256")
    p.add_argument("--environment-version")
    p = sub.add_parser("release")
    mode = p.add_mutually_exclusive_group(required=True)
    mode.add_argument("--baseline-release")
    mode.add_argument("--new-environment-version")
    for name in ("preparation", "plan-sha256", "environment", "environment-sha256", "output",
                 "catalog", "catalog-sha256", "release-version"):
        p.add_argument("--" + name, required=True)
    p = sub.add_parser("archive")
    for name in ("directory", "manifest-sha256", "output"):
        p.add_argument("--" + name, required=True)
    p.add_argument("--kind", choices=("dsnnml_environment", "dsnnml_release"), required=True)
    a = parser.parse_args()
    if a.command == "environment":
        result = environment(a.runtime_records, a.output, preparation=a.preparation,
                             plan_pin=a.plan_sha256, environment_version=a.environment_version)
    elif a.command == "release":
        result = release(
            a.preparation, a.plan_sha256, a.environment, a.environment_sha256, a.output,
            baseline_release=a.baseline_release, catalog=a.catalog,
            catalog_sha256=a.catalog_sha256, release_version=a.release_version,
            new_environment_version=a.new_environment_version,
        )
    else:
        result = archive(a.directory, a.manifest_sha256, a.kind, a.output)
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
