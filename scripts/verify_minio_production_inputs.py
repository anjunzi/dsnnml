"""Owned loopback MinIO acceptance: fresh scoped STS, prepared inputs, real CPU HTTP.

Root is used only to inspect the synthetic bucket and issue restricted sessions.
Algorithm clients never receive root credentials. No delete, restart or deploy.
"""

import argparse
import base64
import hashlib
import json
import os
import re
import subprocess
import sys
import uuid
from contextlib import closing
from dataclasses import asdict
from pathlib import Path

import boto3
from botocore.config import Config
from botocore.exceptions import ClientError

from dsnnml.domain.artifacts import ArtifactRef
from dsnnml.service.s3_artifact_store import S3RemoteArtifactStore, S3StorageProfile
from dsnnml.service.s3_service_config import load_s3_config
from scripts.s3_production_acceptance import SAMPLES, bounded_sample, verify_production_input
from scripts.verify_minio_restart import inspect_owned

BUCKET = "dsnnml-acceptance-20261123-b"


def verify(*, config_root, output, prefix, expected_image, recovery_verifier=None, queue_verifier=None,
           component="LSTMBlackbox", cnn_dimension=None):
    projection = component == "PODProjection"
    identification = component == "PODIdentification"
    multi_input = projection or identification
    if not multi_input:
        request, data, binding = bounded_sample(component, cnn_dimension=cnn_dimension)
    elif cnn_dimension is not None or queue_verifier is not None:
        raise ValueError("POD acceptance has no CNN dimension or queue scenario")
    observed = inspect_owned(expected_image)
    if (observed["status"] != "running" or observed["ports"].get("9000/tcp") != [
            {"HostIp": "127.0.0.1", "HostPort": "19443"}]):
        raise ValueError("owned sandbox is not running with the expected loopback binding")
    if not re.fullmatch(r"acceptance/http-[a-z0-9-]{1,80}", prefix):
        raise ValueError("unique synthetic HTTP acceptance prefix required")
    output.mkdir()
    if projection:
        from scripts.s3_projection_acceptance import projection_sample

        request, data_by_binding = projection_sample(output / "sample")
    elif identification:
        from scripts.s3_identification_acceptance import identification_sample

        request, data_by_binding = identification_sample(output / "sample")
    else:
        data_by_binding = {binding: data}
    report = {"status": "failed", "scope": "owned_minio_prestaged_s3_http_cpu",
              "sandbox": observed, "bucket": BUCKET, "prefix": prefix, "checks": [],
              "component": component, "cnn_custom_dimension": cnn_dimension,
              "production_approved": False, "remote_recovery_qualified": False}
    try:
        raw = json.loads((config_root / "profile.json").read_text(encoding="utf-8"))
        if raw["endpoint_url"] != "https://127.0.0.1:19443":
            raise ValueError("sandbox endpoint differs")
        profile = S3StorageProfile(name="minio-http-acceptance", endpoint_url=raw["endpoint_url"], bucket=BUCKET,
                                   read_prefixes=(prefix + "/",), write_prefixes=(), ca_bundle=raw["ca_bundle"])
        common = dict(endpoint_url=profile.endpoint_url, region_name=profile.region, verify=profile.ca_bundle,
                      config=Config(signature_version="s3v4", proxies={}, connect_timeout=3, read_timeout=5,
                          retries={"total_max_attempts": 1}, s3={"addressing_style": "path"},
                          request_checksum_calculation="when_required", response_checksum_validation="when_required"))
        root_credentials = {"aws_access_key_id": (config_root / "secrets/root-user").read_text(encoding="ascii"),
                            "aws_secret_access_key": (config_root / "secrets/root-password").read_text(encoding="ascii")}
        with closing(boto3.client("s3", **common, **root_credentials)) as owner, closing(
                boto3.client("sts", **common, **root_credentials)) as sts:
            assert owner.get_bucket_versioning(Bucket=BUCKET)["Status"] == "Enabled"
            existing = owner.list_object_versions(Bucket=BUCKET, Prefix=prefix + "/", MaxKeys=1)
            assert not existing.get("Versions") and not existing.get("DeleteMarkers"), "prefix is not new"

            def session(actions, name, allowed_prefix, *, revoke_tag=None):
                policy = {"Version": "2012-10-17", "Statement": [{"Effect": "Allow", "Action": actions,
                    "Resource": [f"arn:aws:s3:::{BUCKET}/{allowed_prefix}/*"]}]}
                def add_revoke_tag(params, **_):
                    params["body"]["TokenRevokeType"] = revoke_tag

                if revoke_tag is not None:
                    sts.meta.events.register("before-call.sts.AssumeRole", add_revoke_tag)
                try:
                    credential = sts.assume_role(RoleArn="arn:aws:iam::000000000000:role/dsnnml-test",
                        RoleSessionName=name, DurationSeconds=3600, Policy=json.dumps(policy))["Credentials"]
                finally:
                    if revoke_tag is not None:
                        sts.meta.events.unregister("before-call.sts.AssumeRole", add_revoke_tag)
                if revoke_tag is not None:
                    payload = credential["SessionToken"].split(".")[1]
                    claims = json.loads(base64.urlsafe_b64decode(payload + "=" * (-len(payload) % 4)))
                    assert claims.get("tokenRevokeType") == revoke_tag, "server did not bind the unique revoke type"
                report.setdefault("session_expirations", {})[name] = credential["Expiration"].isoformat()
                return {"access_key": credential["AccessKeyId"], "secret_key": credential["SecretAccessKey"],
                        "session_token": credential["SessionToken"]}

            writer = session(["s3:GetObject", "s3:GetObjectVersion", "s3:PutObject"], "http-publisher", prefix)
            reader = session(["s3:GetObjectVersion"], "http-reader", prefix)
            denied = session(["s3:GetObjectVersion"], "http-denied", prefix + "/denied")
            if queue_verifier is not None:
                revocation_tag = "dsnnml-queue-" + uuid.uuid4().hex
                queue_reader = session(["s3:GetObjectVersion"], "http-queue", prefix, revoke_tag=revocation_tag)
                report["queue_revocation_type"] = revocation_tag
            report["checks"].append("fresh_one_hour_scoped_sessions_no_root_in_algorithm")
            publisher_profile = S3StorageProfile(**{**asdict(profile), "write_prefixes": (prefix + "/",)})
            approved_sources = []
            with S3RemoteArtifactStore.connect(publisher_profile, **writer) as publisher:
                for binding, data in data_by_binding.items():
                    checksum = "sha256:" + hashlib.sha256(data.read_bytes()).hexdigest()
                    filename = binding.replace(".", "-") + data.suffix if multi_input else "input" + data.suffix
                    uri = publisher.publish_file(data, f"s3://{BUCKET}/{prefix}/{filename}", checksum=checksum)
                    refs = [request["data_bindings"][binding]] if multi_input else request["data_bindings"].values()
                    for ref in refs:
                        ref["uri"] = uri
                    artifact = ArtifactRef.from_value(request["data_bindings"][binding])
                    approved_sources.append({"artifact": artifact.to_dict(), "size_bytes": data.stat().st_size})
            request.update(initialization_policy="runtime_policy" if multi_input else "fresh", idempotency_key="owned-s3-http-acceptance")
            configuration = {"schema_version": "s3-production-service-v1", "profile": asdict(profile),
                "cache_root": str(output / "cache"),
                "approved_sources": approved_sources}
            config_path = output / "service.json"
            config_path.write_text(json.dumps(configuration, ensure_ascii=False, indent=2), encoding="utf-8")
            (output / "request.json").write_text(json.dumps(request, ensure_ascii=False, indent=2), encoding="utf-8")
            digest = hashlib.sha256(config_path.read_bytes()).hexdigest()
            report.update(config_sha256=digest, **({"sources": [item["artifact"] for item in approved_sources]} if multi_input else {"source": artifact.to_dict()}))

            def command(mode, credentials):
                environment = {**os.environ, "DSNNML_S3_ACCESS_KEY": credentials["access_key"],
                    "DSNNML_S3_SECRET_KEY": credentials["secret_key"],
                    "DSNNML_S3_SESSION_TOKEN": credentials["session_token"]}
                result = subprocess.run([sys.executable, "-B", "-m", "scripts.s3_inputs", mode,
                    "--config", str(config_path), "--config-sha256", digest], env=environment,
                    capture_output=True, text=True, timeout=45)
                assert all(value not in result.stdout + result.stderr for value in credentials.values())
                return result.returncode

            assert command("check", reader) == 2 and not (output / "cache").exists()
            assert command("prepare", reader) == 0
            assert command("check", reader) == 0
            report["checks"].append("real_readonly_session_explicit_prepare_and_check_cli")
            before = {p: hashlib.sha256(p.read_bytes()).hexdigest() for p in (output / "cache").rglob("*") if p.is_file()}
            assert command("check", denied) == 2
            assert {p: hashlib.sha256(p.read_bytes()).hexdigest() for p in (output / "cache").rglob("*") if p.is_file()} == before
            report["checks"].append("wrong_scope_session_refused_despite_valid_local_cache")
            with closing(boto3.client("s3", **common, aws_access_key_id=reader["access_key"],
                    aws_secret_access_key=reader["secret_key"], aws_session_token=reader["session_token"])) as limited:
                try:
                    limited.put_object(Bucket=BUCKET, Key=prefix + "/forbidden.bin", Body=b"denied")
                except ClientError as exc:
                    assert exc.response["ResponseMetadata"]["HTTPStatusCode"] == 403
                else:
                    raise AssertionError("read-only session wrote an object")
            report["checks"].append("real_server_denies_algorithm_write")
        # Root clients are now closed; only the read-only session enters the app.
        result = verify_production_input(load_s3_config(config_path, sha256=digest), request, output / "http",
                                         credentials=reader)
        assert result["status"] == "passed"
        if queue_verifier is not None:
            report["queue"] = queue_verifier(
                load_s3_config(config_path, sha256=digest), request, output / "queue",
                credentials=queue_reader, replacement_credentials=reader, revocation_tag=revocation_tag,
            )
            assert report["queue"]["status"] == "passed"
        if recovery_verifier is not None:
            # Opt-in repository acceptance callback, never supplied by HTTP.
            # Root clients are closed; credentials stay in this process only.
            report["recovery"] = recovery_verifier(
                load_s3_config(config_path, sha256=digest), request, output / "recovery",
                credentials=reader, denied_credentials=denied,
            )
            assert report["recovery"]["status"] == "passed"
        report["checks"].extend(result["checks"])
        report.update(status="passed", job_id=result["job_id"], direct_s3_http_input=True,
                      **({"execution_mode": "source_operator_projection", "training_performed": False} if projection else
                         {"execution_mode": "discrete_affine_least_squares", "training_performed": True,
                          "basis_fitted": False, "optimizer_used": False} if identification else
                         {"execution_mode": "offline_model_reduction"} if component in {"KrylovReducer", "BalancedTruncationReducer"} else
                         {"execution_mode": "offline_fit"} if component in {"PODReducer", "DMDReducer", "RBFLifter"} else
                         {"training_episodes": 1, "max_steps_per_episode": 4} if component == "SACAgent" else {"training_epochs": 1}),
                      http_transport=result["http_transport"],
                      http_report_sha256=hashlib.sha256((output / "http/acceptance.json").read_bytes()).hexdigest())
    finally:
        with (output / "acceptance.json").open("x", encoding="utf-8") as stream:
            json.dump(report, stream, ensure_ascii=False, indent=2)
            stream.write("\n")
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config-root", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--prefix", required=True)
    parser.add_argument("--expected-image", required=True)
    parser.add_argument("--component", choices=(*SAMPLES, "PODProjection", "PODIdentification"), default="LSTMBlackbox")
    parser.add_argument("--cnn-dimension", choices=(1, 2, 3), type=int,
                        help="Use the exact bounded custom CNN fixture for this spatial dimension")
    parser.add_argument("--run-minimal-cpu", required=True, action="store_true")
    args = parser.parse_args()
    try:
        result = verify(config_root=args.config_root.resolve(), output=args.output.resolve(),
                        prefix=args.prefix, expected_image=args.expected_image, component=args.component,
                        cnn_dimension=args.cnn_dimension)
    except Exception:
        print("Owned MinIO HTTP acceptance failed; preserve evidence; no credential fallback.")
        raise SystemExit(1) from None
    print(json.dumps({"status": result["status"], "checks": result["checks"]}))


if __name__ == "__main__":
    main()
