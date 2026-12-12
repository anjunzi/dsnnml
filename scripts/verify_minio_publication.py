"""Explicit owned-MinIO output acceptance. Not run by ordinary pytest.

Only a new synthetic prefix is writable, using one-hour restricted STS sessions.
Existing bucket policies, inputs, objects and service state are never changed.
This storage slice does not claim algorithm HTTP or production qualification.
"""

import argparse
import base64
import hashlib
import json
import re
import ssl
import sys
import uuid
from contextlib import closing
from pathlib import Path

import boto3
import httpx
from botocore.auth import S3SigV4Auth
from botocore.awsrequest import AWSRequest
from botocore.config import Config
from botocore.credentials import Credentials
from botocore.exceptions import ClientError, ConnectionClosedError

from dsnnml.service.s3_artifact_store import S3ArtifactStoreError, S3RemoteArtifactStore
from dsnnml.service.s3_publication_config import load_publication_config
from scripts.verify_minio_restart import inspect_owned

BUCKET = "dsnnml-acceptance-20261123-b"
ENDPOINT = "https://127.0.0.1:19443"


def inventory(owner):
    """Read-only identities, never download or modify old objects."""
    rows = []
    for page in owner.get_paginator("list_object_versions").paginate(Bucket=BUCKET):
        for kind in ("Versions", "DeleteMarkers"):
            for item in page.get(kind, []):
                rows.append((item["Key"], item["VersionId"], kind, item.get("ETag"), item.get("Size")))
    return sorted(rows)


def digest_rows(rows):
    return hashlib.sha256(json.dumps(rows, separators=(",", ":")).encode()).hexdigest()


def session(sts, prefix, *, actions, tag=None):
    policy = {"Version": "2012-10-17", "Statement": [{"Effect": "Allow", "Action": actions,
        "Resource": [f"arn:aws:s3:::{BUCKET}/{prefix}*"]}]}

    def bind(params, **_):
        params["body"]["TokenRevokeType"] = tag

    if tag:
        sts.meta.events.register("before-call.sts.AssumeRole", bind)
    try:
        result = sts.assume_role(RoleArn="arn:aws:iam::000000000000:role/dsnnml-test",
            RoleSessionName="stor04-output", DurationSeconds=3600, Policy=json.dumps(policy))["Credentials"]
    finally:
        if tag:
            sts.meta.events.unregister("before-call.sts.AssumeRole", bind)
    if tag:
        encoded = result["SessionToken"].split(".")[1]
        assert json.loads(base64.urlsafe_b64decode(encoded + "=" * (-len(encoded) % 4)))["tokenRevokeType"] == tag
    return dict(access_key=result["AccessKeyId"], secret_key=result["SecretAccessKey"],
                session_token=result["SessionToken"]), result["Expiration"].isoformat()


def sdk(common, credentials):
    return boto3.client("s3", **common, aws_access_key_id=credentials["access_key"],
        aws_secret_access_key=credentials["secret_key"], aws_session_token=credentials["session_token"])


def revoke(profile, credentials, tag):
    """Self-revoke only this new session's unique group; never root/global."""
    assert profile.endpoint_url == ENDPOINT and re.fullmatch(r"dsnnml-output-[0-9a-f]{32}", tag)
    payload = credentials["session_token"].split(".")[1]
    assert json.loads(base64.urlsafe_b64decode(payload + "=" * (-len(payload) % 4)))["tokenRevokeType"] == tag
    request = AWSRequest(method="POST", url=ENDPOINT + "/minio/admin/v3/revoke-tokens/builtin", data=b"")
    S3SigV4Auth(Credentials(credentials["access_key"], credentials["secret_key"], credentials["session_token"]),
               "s3", profile.region).add_auth(request)
    with httpx.Client(verify=ssl.create_default_context(cafile=profile.ca_bundle), trust_env=False,
                      timeout=5, follow_redirects=False) as client:
        response = client.post(request.url, headers=dict(request.headers), content=b"")
        assert response.status_code == 204, "new output session self-revocation failed"


def validate_selection(component, execution_shape, run_minimal_cpu, preparation_failure, service_exit=False,
                       publication_generations=2, graph_variant=None, cnn_variant=None, cnn_saved_lstm=False,
                       graph_saved_gnn=False, graph_derived_pod=False):
    """Resolve explicit target before Docker, credentials or output creation."""
    if type(graph_derived_pod) is not bool or graph_derived_pod and (
            component != "GNNTopologyModel" or execution_shape is not None or not run_minimal_cpu
            or graph_variant not in ("sage-no-pinn", "gat-no-pinn", "gat-fixed-pinn", "sage-two-vars", "sage-automatic")
            or cnn_variant is not None or cnn_saved_lstm is not False or graph_saved_gnn is not False):
        raise ValueError("graph-derived-pod requires explicit GNN variant CPU acceptance")
    if type(graph_saved_gnn) is not bool or graph_saved_gnn and (
            component != "GNNTopologyModel" or execution_shape is not None or not run_minimal_cpu
            or graph_variant not in ("sage-no-pinn", "gat-no-pinn", "gat-fixed-pinn", "sage-two-vars")
            or cnn_variant is not None or cnn_saved_lstm is not False):
        raise ValueError("graph-saved-gnn requires explicit GNN variant CPU acceptance")
    if type(cnn_saved_lstm) is not bool or cnn_saved_lstm and (
            component is not None or execution_shape != "cnn_temporal_v1"
            or not run_minimal_cpu or graph_variant is not None):
        raise ValueError("cnn-saved-lstm requires explicit CNN temporal CPU acceptance")
    if cnn_variant is not None:
        if (cnn_variant not in {"custom1d", "custom2d", "custom3d"}
                or component is not None or execution_shape != "cnn_temporal_v1"
                or not run_minimal_cpu or graph_variant is not None):
            raise ValueError("cnn-variant requires explicit CNN temporal CPU acceptance")
    if graph_variant is not None:
        if graph_variant not in {"gat-no-pinn", "gat-fixed-pinn", "sage-no-pinn", "sage-two-vars"} and not (
                graph_derived_pod and graph_variant == "sage-automatic"):
            raise ValueError("unsupported graph acceptance variant")
        if component != "GNNTopologyModel" or execution_shape is not None:
            raise ValueError("graph-variant requires explicit GNNTopologyModel without execution-shape")
    if type(publication_generations) is not int or publication_generations not in {2, 3}:
        raise ValueError("publication-generations must be 2 or 3")
    if publication_generations == 3:
        if not service_exit:
            raise ValueError("three publication generations require --service-exit")
        if not (component in {"FieldSurrogate", "GNNTopologyModel"} and execution_shape is None
                or component is None and execution_shape in {"same_grid_temporal_v1", "cnn_temporal_v1"}):
            raise ValueError("three-generation acceptance requires a qualified field or temporal target")
    if service_exit:
        if preparation_failure:
            raise ValueError("service-exit and preparation-failure are mutually exclusive")
        if not run_minimal_cpu:
            raise ValueError("service-exit requires --run-minimal-cpu")
        if not (component in {"FieldSurrogate", "GNNTopologyModel"} and execution_shape is None
                or component is None and execution_shape in {"same_grid_temporal_v1", "cnn_temporal_v1"}):
            raise ValueError("service-exit currently qualifies fixed/explicit field or preset temporal only")
        if sys.platform != "linux":
            raise ValueError("service-exit CPU acceptance requires Linux before Docker or credential access")
    if execution_shape is not None:
        if execution_shape not in {"same_grid_temporal_v1", "cnn_temporal_v1"}:
            raise ValueError("unsupported acceptance execution shape")
        if component is not None:
            raise ValueError("component and execution-shape are mutually exclusive")
        if not run_minimal_cpu:
            raise ValueError("temporal shape requires --run-minimal-cpu")
        if sys.platform != "linux":
            raise ValueError("temporal CPU acceptance requires Linux before Docker or credential access")
        return None
    component = "LSTMBlackbox" if component is None else component
    if component not in {"LSTMBlackbox", "FieldSurrogate", "GNNTopologyModel"}:
        raise ValueError("unsupported acceptance component")
    if component != "LSTMBlackbox" and not run_minimal_cpu:
        raise ValueError("field component requires --run-minimal-cpu")
    if component != "LSTMBlackbox" and sys.platform != "linux":
        raise ValueError("field CPU acceptance requires Linux before Docker or credential access")
    if preparation_failure and not run_minimal_cpu:
        raise ValueError("--preparation-failure requires --run-minimal-cpu")
    return component


def verify(*, config_root, output, prefix, expected_image, run_minimal_cpu=False, preparation_failure=False,
           component=None, execution_shape=None, service_exit=False, publication_generations=2, graph_variant=None,
           cnn_variant=None, cnn_saved_lstm=False, graph_saved_gnn=False, graph_derived_pod=False):
    component = validate_selection(component, execution_shape, run_minimal_cpu, preparation_failure,
                                   service_exit, publication_generations, graph_variant, cnn_variant, cnn_saved_lstm,
                                   graph_saved_gnn, graph_derived_pod)
    if not isinstance(prefix, str) or re.fullmatch(r"acceptance/output-[a-z0-9-]{1,80}/", prefix) is None:
        raise ValueError("new bounded synthetic output prefix required")
    if sys.version_info[:3] != (3, 8, 20):
        raise ValueError("Python 3.8.20 acceptance baseline required")
    config_root, output = Path(config_root).resolve(), Path(output).resolve()
    if output.exists():
        raise ValueError("new evidence directory required; previous results preserved")
    observed = inspect_owned(expected_image)
    if observed["status"] != "running" or observed["ports"].get("9000/tcp") != [
            {"HostIp": "127.0.0.1", "HostPort": "19443"}]:
        raise ValueError("existing owned loopback MinIO must already be running")
    raw = json.loads((config_root / "profile.json").read_text("utf-8"))
    if raw["endpoint_url"] != ENDPOINT:
        raise ValueError("wrong local acceptance endpoint")
    # The existing CA belongs to this config directory on both Windows and WSL.
    # Never disable verification or silently select a different trust source.
    raw["ca_bundle"] = str(config_root / "certs/public.crt")
    common = dict(endpoint_url=ENDPOINT, region_name="us-east-1", verify=raw["ca_bundle"],
        config=Config(signature_version="s3v4", proxies={}, connect_timeout=3, read_timeout=5,
            retries={"total_max_attempts": 1}, s3={"addressing_style": "path"},
            request_checksum_calculation="when_required", response_checksum_validation="when_required"))
    owner_credentials = dict(aws_access_key_id=(config_root / "secrets/root-user").read_text("ascii"),
                             aws_secret_access_key=(config_root / "secrets/root-password").read_text("ascii"))
    output.mkdir()
    scope = "real_minio_output_storage_only"
    if run_minimal_cpu:
        scope = ("real_minio_preparation_lstm_cpu_http" if preparation_failure else "real_minio_output_lstm_cpu_http")
        if execution_shape is not None:
            scope = "real_minio_preparation_" if preparation_failure else "real_minio_output_"
            scope += ("cnn_temporal_cpu_http" if execution_shape == "cnn_temporal_v1"
                      else "same_grid_temporal_cpu_http")
        elif component != "LSTMBlackbox":
            scope = ("real_minio_preparation_" if preparation_failure else "real_minio_output_")
            scope += ("fixed_field" if component == "FieldSurrogate" else "explicit_field") + "_cpu_http"
        if service_exit:
            target_scope = ("cnn_temporal" if execution_shape == "cnn_temporal_v1" else
                            "same_grid_temporal" if execution_shape == "same_grid_temporal_v1" else
                            "fixed_field" if component == "FieldSurrogate" else "explicit_field")
            scope = ("real_minio_multigeneration_" if publication_generations == 3 else
                     "real_minio_service_exit_") + target_scope + "_cpu_http"
    target = dict(execution_shape=execution_shape) if execution_shape is not None else dict(component=component)
    if graph_saved_gnn or graph_derived_pod:
        variant_scope = "graph_derived_pod" if graph_derived_pod else "graph_saved_gnn"
        target.update(variant_scope=variant_scope, graph_variant=graph_variant, **{variant_scope: True})
        window = ("multigeneration" if publication_generations == 3 else "service_exit" if service_exit
                  else "preparation" if preparation_failure else "output")
        scope = "real_minio_" + window + "_" + graph_variant + (
            "_derived_pod_cpu_http" if graph_derived_pod else "_saved_gnn_cpu_http")
    if cnn_variant is not None or cnn_saved_lstm:
        target.update(variant_scope="cnn_saved_lstm" if cnn_saved_lstm else "custom_cnn_preset_lstm", cnn_variant=cnn_variant)
        if cnn_saved_lstm:
            target["cnn_saved_lstm"] = True
        window = ("multigeneration" if publication_generations == 3 else "service_exit" if service_exit
                  else "preparation" if preparation_failure else "output")
        scope = "real_minio_" + window + "_" + (cnn_variant or "preset2d") + (
            "_saved_lstm_temporal_cpu_http" if cnn_saved_lstm else "_temporal_cpu_http")
    # A failed HTTP helper may already have trained and retained partial artifacts.
    # Unknown is not False. Its completed result, not a requested flag, proves work.
    report = dict(status="failed", scope=scope, prefix=prefix, bucket=BUCKET, **target,
        sandbox=observed, checks=[], python=sys.version.split()[0],
        training_requested=run_minimal_cpu, training_executed=None if run_minimal_cpu else False,
        http_acceptance_phase="not_started",
        algorithm_http_verified=False, production_approved=False, old_objects_modified=False,
        policies_changed=False, secrets_written=False, actual_network_reply_loss=False,
        lost_reply_mode="real remote commit; discard successful SDK result once at external transport seam")
    try:
        with closing(boto3.client("s3", **common, **owner_credentials)) as owner, closing(
                boto3.client("sts", **common, **owner_credentials)) as sts:
            assert owner.get_bucket_versioning(Bucket=BUCKET).get("Status") == "Enabled"
            try:
                lifecycle = owner.get_bucket_lifecycle_configuration(Bucket=BUCKET).get("Rules", [])
            except ClientError as exc:
                if exc.response.get("Error", {}).get("Code") != "NoSuchLifecycleConfiguration":
                    raise
                lifecycle = []
            assert not lifecycle, "existing lifecycle needs review; never change old bucket settings"
            before = inventory(owner)
            assert not any(row[0].startswith(prefix) for row in before), "prefix already occupied"
            report.update(old_version_count=len(before), old_version_identity_sha256=digest_rows(before),
                          versioning="Enabled", lifecycle_rules=0, retention="retain all synthetic versions; no deletion scheduled, not Object Lock")
            allowed = prefix + "objects/"
            tag = "dsnnml-output-" + uuid.uuid4().hex
            writer, expires = session(sts, allowed, actions=["s3:GetObject", "s3:GetObjectVersion", "s3:PutObject"], tag=tag)
            reader, _ = session(sts, allowed, actions=["s3:GetObjectVersion"])
            report.update(writer_expiration=expires, revocation_type=tag)
            config_raw = dict(schema_version="s3-publication-service-v1", profile=dict(name="stor04-real-output",
                endpoint_url=ENDPOINT, bucket=BUCKET, read_prefixes=[allowed], write_prefixes=[allowed],
                ca_bundle=raw["ca_bundle"], max_object_bytes=1048576, max_publication_bytes=3145728,
                transfer_timeout_seconds=15))
            if execution_shape is not None:
                version = "v4" if execution_shape == "cnn_temporal_v1" else "v3"
                config_raw.update(schema_version="s3-publication-service-" + version, execution_shape=execution_shape)
                if cnn_variant is not None:
                    config_raw.update(schema_version="s3-publication-service-v5", variant_scope="custom_cnn_preset_lstm")
                if cnn_saved_lstm:
                    config_raw.update(schema_version="s3-publication-service-v6", variant_scope="cnn_saved_lstm")
            elif component != "LSTMBlackbox":
                config_raw.update(schema_version="s3-publication-service-v2", component=component)
                if graph_saved_gnn:
                    config_raw.update(schema_version="s3-publication-service-v7", variant_scope="graph_saved_gnn")
                if graph_derived_pod:
                    config_raw.update(schema_version="s3-publication-service-v8", variant_scope="graph_derived_pod")
            config_path = output / "output.json"
            config_path.write_text(json.dumps(config_raw, indent=2), encoding="utf-8")
            approved = hashlib.sha256(config_path.read_bytes()).hexdigest()
            config = load_publication_config(config_path, sha256=approved)
            report["output_config_sha256"] = approved
            if run_minimal_cpu:
                if service_exit:
                    from tests.service.minio_service_exit_acceptance import verify_http
                elif preparation_failure:
                    from tests.service.minio_preparation_acceptance import verify_http
                elif execution_shape == "cnn_temporal_v1":
                    from tests.service.minio_cnn_publication_acceptance import verify_http
                elif execution_shape is not None or component != "LSTMBlackbox":
                    from tests.service.minio_field_publication_acceptance import verify_http
                else:
                    from tests.service.minio_publication_acceptance import verify_http

                replacement, _ = session(sts, allowed, actions=["s3:GetObject", "s3:GetObjectVersion", "s3:PutObject"])
                report["http_acceptance_phase"] = "entered"
                result = verify_http(output=output, config=config, config_path=config_path,
                    common=common, writer=writer, replacement=replacement, tag=tag, owner=owner,
                    **({"publication_generations": publication_generations} if service_exit else {}),
                    **({"graph_variant": graph_variant} if graph_variant is not None else {}),
                    **({"cnn_variant": cnn_variant} if cnn_variant is not None else {}),
                    **({"cnn_saved_lstm": True} if cnn_saved_lstm else {}),
                    **({"graph_saved_gnn": True} if graph_saved_gnn else {}),
                    **({"graph_derived_pod": True} if graph_derived_pod else {}))
                # Preserve completed observations if the final inventory fails.
                # Only all final checks below may mark the overall report passed.
                report.update(result, status="failed", http_acceptance_phase="returned")
                after = inventory(owner)
                old_after = [row for row in after if not row[0].startswith(prefix)]
                assert old_after == before, "old version identities changed during HTTP acceptance"
                new_rows = [row for row in after if row[0].startswith(prefix)]
                assert len(new_rows) == (3 if component == "LSTMBlackbox" else 4) and all(row[2] == "Versions" for row in new_rows)
                report.update(status="passed",
                    new_objects=new_rows, old_version_identity_after_sha256=digest_rows(old_after))
                return report
            source = output / "synthetic.bin"
            source.write_bytes(b"DSNNML STOR04 fixed publication synthetic bytes\n")
            checksum = "sha256:" + hashlib.sha256(source.read_bytes()).hexdigest()
            destination = f"s3://{BUCKET}/{allowed}receipt.bin"
            with closing(sdk(common, writer)) as client:
                store = S3RemoteArtifactStore(config.profile, client=client)
                pinned = store.publish_file(source, destination, checksum=checksum)
                assert store.publish_file(source, destination, checksum=checksum) == pinned
                report["checks"].append("real_conditional_duplicate_publish_one_fixed_version")
                with store.open_reader(pinned) as body:
                    assert body.read() == source.read_bytes()
                # Keep SigV4, TLS, actual PutObject and remote version real. Only
                # discard its result; do not claim a physical network failure.
                lost = []

                def discard(parsed, **_):
                    if not lost:
                        assert parsed.get("VersionId")
                        lost.append(parsed["VersionId"])
                        raise ConnectionClosedError(endpoint_url=ENDPOINT)

                client.meta.events.register("after-call.s3.PutObject", discard)
                try:
                    recovered = store.publish_file(source, f"s3://{BUCKET}/{allowed}lost.bin", checksum=checksum)
                finally:
                    client.meta.events.unregister("after-call.s3.PutObject", discard)
                assert len(lost) == 1 and lost[0] in recovered
                report["checks"].append("committed_put_discarded_sdk_reply_reconciled_by_fixed_version_full_read")
                try:
                    client.put_object(Bucket=BUCKET, Key=prefix + "forbidden.bin", Body=b"synthetic-only")
                except ClientError as exc:
                    assert exc.response["ResponseMetadata"]["HTTPStatusCode"] == 403
                else:
                    raise AssertionError("server accepted write outside restricted child prefix")
                report["checks"].append("real_server_denies_write_outside_scoped_output_child")
                revoke(config.profile, writer, tag)
                try:
                    store.open_reader(pinned)
                except S3ArtifactStoreError:
                    pass
                else:
                    raise AssertionError("revoked publisher retained read permission")
                report["checks"].append("unique_output_session_self_revocation_blocks_fixed_read")
            with closing(sdk(common, reader)) as client:
                store = S3RemoteArtifactStore(config.profile, client=client)
                with store.open_reader(pinned) as body:
                    assert body.read() == source.read_bytes()
                try:
                    store.publish_file(source, f"s3://{BUCKET}/{allowed}reader-forbidden.bin", checksum=checksum)
                except S3ArtifactStoreError:
                    pass
                else:
                    raise AssertionError("independent reader unexpectedly published")
                report["checks"].append("independent_reader_unaffected_by_writer_revocation_and_cannot_write")
            after = inventory(owner)
            old_after = [row for row in after if not row[0].startswith(prefix)]
            new_rows = [row for row in after if row[0].startswith(prefix)]
            assert old_after == before, "old version identities changed during acceptance"
            assert len(new_rows) == 2 and all(row[2] == "Versions" for row in new_rows)
            report.update(status="passed", fixed_receipts=[pinned, recovered], new_objects=new_rows,
                          old_version_identity_after_sha256=digest_rows(old_after))
            report["checks"].append("old_version_identity_inventory_unchanged_two_new_objects_only")
    finally:
        with (output / "acceptance.json").open("x", encoding="utf-8") as stream:
            json.dump(report, stream, ensure_ascii=False, indent=2)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--prefix", required=True)
    parser.add_argument("--expected-image", required=True)
    parser.add_argument("--run-minimal-cpu", action="store_true", help="One-epoch selected model then publication-only HTTP retry; Linux only")
    parser.add_argument("--component", choices=["LSTMBlackbox", "FieldSurrogate", "GNNTopologyModel"],
                        help="Default preserves LSTM v1; field models use separate v2 and require --run-minimal-cpu")
    parser.add_argument("--graph-variant", choices=["gat-no-pinn", "gat-fixed-pinn", "sage-no-pinn", "sage-two-vars", "sage-automatic"],
                        help="Existing preset v2 GAT with/without fixed scalar PINN or SAGE scalar/two-variable without PINN, or v7 with --graph-saved-gnn; requires explicit GNNTopologyModel and CPU; reply-loss, preparation or publisher-exit with two/three generations")
    parser.add_argument("--graph-saved-gnn", action="store_true",
                        help="Separate v7 saved GNN with preset POD and original decoder; requires explicit --graph-variant and GNNTopologyModel CPU; four failure windows; not production approval")
    parser.add_argument("--graph-derived-pod", action="store_true",
                        help="Separate v8 derived POD plus saved GNN and original decoder; requires explicit GNNTopologyModel CPU and graph-variant (sage-automatic only here); excludes graph-saved-gnn; not production approval")
    parser.add_argument("--execution-shape", choices=["same_grid_temporal_v1", "cnn_temporal_v1"],
                        help="Separate v3 POD/LSTM or v4 frozen CNN/LSTM composition; excludes --component and requires --run-minimal-cpu")
    parser.add_argument("--cnn-variant", choices=["custom1d", "custom2d", "custom3d"],
                        help="Separate v5 custom CNN plus preset LSTM, or v6 with --cnn-saved-lstm; CNN temporal CPU reply-loss, preparation or service-exit (2/3 generations); not production approval")
    parser.add_argument("--cnn-saved-lstm", action="store_true",
                        help="Separate v6 saved LSTM with preset2d CNN, or selected --cnn-variant; requires explicit CNN temporal CPU; four failure windows; not production approval")
    parser.add_argument("--preparation-failure", action="store_true", help="LSTM, fixed/explicit field or preset same-grid/CNN temporal: new synthetic preparation commit/return failure and actual owner exit; requires --run-minimal-cpu")
    parser.add_argument("--service-exit", action="store_true", help="Fixed/explicit field or preset same-grid/CNN temporal: terminate the owned live HTTP publisher after a real metadata PUT; strict publication-only retry, requires --run-minimal-cpu; excludes --preparation-failure")
    parser.add_argument("--publication-generations", type=int, choices=[2, 3], default=2,
                        help="Default 2 preserves one exit; 3 adds a second owned publisher exit after real manifest PUT, fixed/explicit field or preset same-grid/CNN temporal, requires --service-exit")
    args = parser.parse_args()
    try:
        validate_selection(args.component, args.execution_shape, args.run_minimal_cpu, args.preparation_failure,
                           args.service_exit, args.publication_generations, args.graph_variant, args.cnn_variant,
                           args.cnn_saved_lstm, args.graph_saved_gnn, args.graph_derived_pod)
    except ValueError as exc:
        parser.error(str(exc))
    result = verify(config_root=args.config, output=args.output, prefix=args.prefix,
                    expected_image=args.expected_image, run_minimal_cpu=args.run_minimal_cpu,
                    preparation_failure=args.preparation_failure, component=args.component,
                    execution_shape=args.execution_shape, service_exit=args.service_exit,
                    publication_generations=args.publication_generations, graph_variant=args.graph_variant,
                    cnn_variant=args.cnn_variant, cnn_saved_lstm=args.cnn_saved_lstm,
                    graph_saved_gnn=args.graph_saved_gnn, graph_derived_pod=args.graph_derived_pod)
    print(json.dumps({"status": result["status"], "checks": result["checks"]}))


if __name__ == "__main__":
    main()
