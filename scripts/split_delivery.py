"""Create two independently pinned offline packages. Never deploy a service."""

import argparse
import json
import shutil
import zipfile
from pathlib import Path

from scripts import offline_delivery as old
from scripts.audit_wheel_identity import audit
from scripts.environment_reuse import check as check_reuse
from scripts.environment_reuse import source_contract, verify_wheel_reuse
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


def environment(records, output):
    records = Path(records).resolve()
    images = old.read(records / "images.json")
    if set(images) != {"cpu", "gpu"}:
        raise ValueError("two runtime identities required")
    for item in images.values():
        current = old.docker_info(item["tag"])
        if (
            current["Id"] != item["image_id"]
            or current["Architecture"] != "amd64"
            or current["Os"] != "linux"
        ):
            raise ValueError("runtime identity changed")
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
    )
    verify_environment(folder, result["manifest_sha256"])
    return result


def release(preparation, plan_pin, env, env_pin, output, *, baseline_release,
            catalog, catalog_sha256, release_version):
    preparation, env = Path(preparation).resolve(), Path(env).resolve()
    plan = old.verify(preparation, plan_pin)
    if plan["source"]["clean"] is not True:
        raise ValueError("formal release requires clean committed preparation")
    # Refuse changed/unknown runtime requirements before inspecting Docker or
    # creating output. The baseline and version labels are independently pinned.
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
    decision["wheel_dependency_contract_sha256"] = verify_wheel_reuse(
        baseline_release, wheels[0], decision["package_version"])
    if source_contract(folder / "source")["source_snapshot_sha256"] != decision["source_snapshot_sha256"]:
        raise ValueError("source changed after environment reuse decision")
    old.write(folder / "environment-reuse.json", decision)
    old.write(folder / "wheel-identity.json", identity)
    for name in (
        "Dockerfile.application",
        "compose.offline.yaml",
        "compose.offline.gpu.yaml",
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
        delivery_identity=dict(
            environment_version=decision["environment_version"],
            release_version=decision["release_version"],
            package_version=decision["package_version"],
            baseline_release_sha256=decision["baseline_release_sha256"],
            contract_sha256=decision["contract_sha256"],
            reuse_report_sha256=old.sha(folder / "environment-reuse.json"),
        ),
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
            stream.write(folder / name, folder.name + "/" + name)
    if inventory(folder) != files:
        raise ValueError("package changed during transport archive creation")
    return dict(archive=str(output), sha256=old.sha(output), size=output.stat().st_size)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("environment")
    p.add_argument("--runtime-records", required=True)
    p.add_argument("--output", required=True)
    p = sub.add_parser("release")
    for name in ("preparation", "plan-sha256", "environment", "environment-sha256", "output",
                 "baseline-release", "catalog", "catalog-sha256", "release-version"):
        p.add_argument("--" + name, required=True)
    p = sub.add_parser("archive")
    for name in ("directory", "manifest-sha256", "output"):
        p.add_argument("--" + name, required=True)
    p.add_argument("--kind", choices=("dsnnml_environment", "dsnnml_release"), required=True)
    a = parser.parse_args()
    if a.command == "environment":
        result = environment(a.runtime_records, a.output)
    elif a.command == "release":
        result = release(
            a.preparation, a.plan_sha256, a.environment, a.environment_sha256, a.output,
            baseline_release=a.baseline_release, catalog=a.catalog,
            catalog_sha256=a.catalog_sha256, release_version=a.release_version,
        )
    else:
        result = archive(a.directory, a.manifest_sha256, a.kind, a.output)
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
