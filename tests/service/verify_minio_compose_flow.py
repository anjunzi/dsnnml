"""Explicit, local-only opt-in. Fresh MinIO tmpfs and synthetic jobs; no production endpoints."""

import argparse
import hashlib
import ipaddress
import json
import os
import re
import secrets
import socket
import subprocess
import tempfile
import time
from contextlib import closing, contextmanager
from datetime import datetime, timedelta, timezone
from pathlib import Path
from urllib.parse import parse_qs, unquote, urlsplit

import boto3
import httpx
import numpy as np
import onnxruntime as ort
from botocore.config import Config
from cryptography import x509
from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric import rsa
from cryptography.x509.oid import NameOID

from dsnnml.service.s3_artifact_store import object_uri
from scripts.s3_production_acceptance import ROOT, bounded_sample
from scripts.verify_minio_publication import BUCKET, sdk, session

MINIO = "sha256:8716ebaf1858c6978b1b830ac24b8a1229c696b424492f147c3b5c8bf5f57736"
DEPLOY = ROOT / "deployment/docker"


def docker(*args, env=None):
    result = subprocess.run(["docker", *args], env=env, capture_output=True, text=True, timeout=100)
    if result.returncode:
        raise RuntimeError(result.stderr[-700:])
    return result.stdout.strip()


def write(path, obj):
    data = json.dumps(obj, sort_keys=True).encode()
    with path.open("xb") as output:
        output.write(data)
    return hashlib.sha256(data).hexdigest()


def certificate(folder):
    key = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    name = x509.Name([x509.NameAttribute(NameOID.COMMON_NAME, "dsnnml-test")])
    now = datetime.now(timezone.utc)
    cert = (x509.CertificateBuilder().subject_name(name).issuer_name(name).public_key(key.public_key())
            .serial_number(x509.random_serial_number()).not_valid_before(now - timedelta(minutes=5))
            .not_valid_after(now + timedelta(hours=2)).add_extension(x509.SubjectAlternativeName([
                x509.IPAddress(ipaddress.ip_address("127.0.0.1")), x509.DNSName("storage-test")]), critical=False)
            .add_extension(x509.BasicConstraints(ca=True, path_length=None), critical=True)
            .sign(key, hashes.SHA256()))
    (folder / "public.crt").write_bytes(cert.public_bytes(serialization.Encoding.PEM))
    (folder / "private.key").write_bytes(key.private_bytes(
        serialization.Encoding.PEM, serialization.PrivateFormat.PKCS8, serialization.NoEncryption()))


def wait_http(endpoint, verify=True):
    with httpx.Client(verify=verify, trust_env=False, timeout=3) as client:
        deadline = time.monotonic() + 70
        while time.monotonic() < deadline:
            try:
                if client.get(endpoint).status_code == 200:
                    return
            except httpx.TransportError:
                pass
            time.sleep(.5)
    raise RuntimeError("health timeout: " + endpoint)


@contextmanager
def storage(root):
    certs = root / "certs"
    certs.mkdir()
    certificate(certs)
    owner = secrets.token_hex(10)
    password = secrets.token_hex(25)
    for name, value in (("user", owner), ("password", password)):
        (certs / name).write_text(value, encoding="ascii")
    cid = docker("run", "--detach", "--pull=never", "--rm", "--cap-drop=ALL", "--security-opt=no-new-privileges:true",
                 "--publish", "127.0.0.1::9000", "--mount", f"type=bind,src={certs},dst=/certs,readonly",
                 "--tmpfs", "/data:rw,size=1g,mode=1777", "-e", "MINIO_ROOT_USER_FILE=/certs/user",
                 "-e", "MINIO_ROOT_PASSWORD_FILE=/certs/password", "-e", "MINIO_BROWSER=off",
                 MINIO, "server", "/data", "--address", ":9000", "--certs-dir", "/certs")
    assert re.fullmatch("[a-f0-9]{64}", cid)
    try:
        endpoint = "https://" + docker("port", cid, "9000/tcp")
        ca = str(certs / "public.crt")
        wait_http(endpoint + "/minio/health/live", ca)
        common = dict(endpoint_url=endpoint, region_name="us-east-1", verify=ca, config=Config(
            signature_version="s3v4", proxies={}, connect_timeout=5, read_timeout=10,
            s3={"addressing_style": "path"}, request_checksum_calculation="when_required",
            response_checksum_validation="when_required"))
        admin = dict(aws_access_key_id=owner, aws_secret_access_key=password)
        with closing(boto3.client("s3", **common, **admin)) as bucket, closing(
                boto3.client("sts", **common, **admin)) as sts:
            bucket.create_bucket(Bucket=BUCKET)
            bucket.put_bucket_versioning(Bucket=BUCKET, VersioningConfiguration={"Status": "Enabled"})
            read = ["s3:GetObjectVersion"]
            put = read + ["s3:GetObject", "s3:PutObject"]
            creds = {role: session(sts, prefix, actions=actions)[0] for role, prefix, actions in (
                ("reader", "datasets/", read), ("uploader", "datasets/", put),
                ("writer", "models/", put), ("audit", "models/", read))}
            limited, _ = session(sts, "models/publications/*/objects/model.onnx", actions=put)
        print("isolated storage ready", flush=True)
        with closing(sdk(common, creds.pop("uploader"))) as uploader, closing(sdk(common, creds.pop("audit"))) as audit:
            yield cid, creds, uploader, audit, limited
    finally:
        docker("stop", "--time", "10", cid)


def configuration(root, image, creds, port):
    for name in ("data", "jobs", "cache", "conf"):
        (root / name).mkdir()
    (root / "conf/ca.crt").write_bytes((root / "certs/public.crt").read_bytes())
    profile = dict(endpoint_url="https://storage-test:9000", ca_bundle="/etc/dsnnml/storage/ca.crt",
                   bucket=BUCKET, max_object_bytes=1024**3, max_publication_bytes=2 * 1024**3)
    inp = write(root / "conf/input.json", dict(schema_version="s3-production-service-v2",
        profile=dict(profile, name="reader", read_prefixes=["datasets/"]), approved_sources=[],
        max_cache_bytes=2 * 1024**3, cache_root="/var/lib/dsnnml/cache"))
    out = write(root / "conf/output.json", dict(schema_version="s3-publication-service-v9",
        components=["LSTMBlackbox", "FieldSurrogate", "GNNTopologyModel"],
        profile=dict(profile, name="writer", read_prefixes=["models/"], write_prefixes=["models/"])))
    token = secrets.token_hex(32)
    write(root / "backend.json", dict(creds, api_token=token))
    return token, dict(os.environ, DSNNML_IMAGE=image, DSNNML_PORT=str(port), DSNNML_DATA_DIR=str(root / "data"),
                       DSNNML_JOBS_DIR=str(root / "jobs"), DSNNML_S3_INPUT_SHA256=inp, DSNNML_S3_OUTPUT_SHA256=out,
                       DSNNML_S3_CONFIG_DIR=str(root / "conf"), DSNNML_S3_SECRET_FILE=str(root / "backend.json"),
                       DSNNML_S3_CACHE_DIR=str(root / "cache"), DSNNML_GPU_ID="0")


def infer(model, component):
    options = ort.SessionOptions()
    options.intra_op_num_threads = 1
    session_ = ort.InferenceSession(model, sess_options=options, providers=["CPUExecutionProvider"])
    fixed = component == "FieldSurrogate"
    if fixed:
        assert session_.get_inputs()[0].shape[0] == session_.get_outputs()[0].shape[0] == 1
    for batch in ((1,) if fixed else (1, 2, 4)):
        values = {node.name: np.full(tuple(batch if isinstance(d, str) else d for d in node.shape),
                                    .25, dtype=np.float32) for node in session_.get_inputs()}
        for _ in range(4):
            result = session_.run(None, values)
            assert result[0].shape[0] == batch and all(np.isfinite(y).all() for y in result)
            for item, array in zip(session_.get_outputs()[1:], result[1:]):
                values[item.name[:-4]] = array


def exercise(api, device, component, uploader, audit, repair=None):
    _, path, key = bounded_sample(component)
    body = json.loads((ROOT / "sample_data/minio" / (component + ".json")).read_bytes())
    data = path.read_bytes()
    obj = "datasets/" + path.name
    version = uploader.put_object(Bucket=BUCKET, Key=obj, Body=data)["VersionId"]
    ref = body["data_bindings"][key]
    ref.update(uri=object_uri(BUCKET, obj, version))
    assert ref["metadata"]["size_bytes"] == len(data)
    assert ref["checksum"] == "sha256:" + hashlib.sha256(data).hexdigest()
    for name in body["data_bindings"]:
        body["data_bindings"][name] = ref
    body.update(device=device, publication_required=True, idempotency_key=component+"-"+device.replace(":", "-"))
    if repair:
        body["idempotency_key"] += "-publication-fault"
    pre = api.post("/production-orders/validate", json=body).raise_for_status().json()
    print(component, device, "preflight", pre["submission_ready"], [v["code"] for v in pre["error_items"]], flush=True)
    assert pre["submission_ready"] and pre["resolved_device"] == device, pre["error_items"][:1] or pre["warning_items"][:1]
    run = api.post("/production-orders", json=body).raise_for_status().json()["job_id"]
    deadline = time.monotonic() + 150
    while True:
        job = api.get("/jobs/" + run).raise_for_status().json()
        if job["status"] in ("succeeded", "failed", "canceled"):
            break
        assert time.monotonic() < deadline
        time.sleep(.5)
    if repair:
        failed = job["publication"]
        assert job["status"] == failed["status"] == "failed" and set(failed["objects"]) == {"model"}, failed
        scope_changed = repair()
        response = api.post(f"/jobs/{run}/retry", json={"idempotency_key": "recover-card"})
        if scope_changed:
            assert response.status_code == 409 and response.json()["error"]["code"] == "JOB_RETRY_CONFLICT"
            assert len(api.get("/jobs").json()["jobs"]) == 1
            print("changed PID/mount namespaces refused safely", flush=True)
            return
        assert response.status_code == 202, (response.status_code, response.json()["error"]["code"],
                                             response.json()["error"]["message"])
        retry = response.json()
        deadline = time.monotonic() + 90
        while True:
            job = api.get("/jobs/" + retry["job_id"]).raise_for_status().json()
            if job["status"] in ("failed", "succeeded", "canceled"):
                break
            assert time.monotonic() < deadline
            time.sleep(.5)
        assert job["publication"]["source_run_id"] == run
        assert job["publication"]["objects"]["model"] == failed["objects"]["model"]
        print("only-publication retry retained exact model version", run, retry["job_id"], flush=True)
    assert job["status"] == "succeeded" and job["device"] == device, (job["status"], job.get("error"))
    pub = job["publication"]
    assert pub["status"] == "succeeded" and pub["publication_only"] == bool(repair)
    assert len(pub["objects"]) == (3 if component == "LSTMBlackbox" else 4)
    for role, receipt in pub["objects"].items():
        link = urlsplit(receipt["uri"])
        assert link.netloc == BUCKET and link.path.startswith("/models/")
        response = audit.get_object(Bucket=BUCKET, Key=unquote(link.path[1:]),
                                    VersionId=parse_qs(link.query)["versionId"][0])
        with closing(response["Body"]) as stream:
            raw = stream.read()
        assert len(raw) == receipt["size_bytes"] and "sha256:" + hashlib.sha256(raw).hexdigest() == receipt["checksum"]
        if role == "model":
            if not repair:
                assert api.get(f"/jobs/{run}/model").raise_for_status().content == raw
            infer(raw, component)
    print(component, device, run, "readback+inference OK", sorted(pub["objects"]), flush=True)
    return body, run


def run(args):
    assert re.fullmatch("sha256:[0-9a-f]{64}", args.image)
    assert docker("image", "inspect", "--format", "{{.Id}}", args.image) == args.image
    project = "dsnnmltest" + secrets.token_hex(6)
    with tempfile.TemporaryDirectory(dir=ROOT / ".artifact-work", prefix="minio-loop-") as tmp:
        root = Path(tmp)
        with storage(root) as (cid, creds, uploader, audit, limited):
            with socket.socket() as sock:
                sock.bind(("127.0.0.1", 0))
                port = sock.getsockname()[1]
            token, env = configuration(root, args.image, dict(creds, writer=limited) if args.retry_only or args.rotate else creds, port)
            files = [DEPLOY / "compose.offline.yaml", DEPLOY / "compose.offline.s3.yaml"]
            if args.gpu:
                files.append(DEPLOY / "compose.offline.gpu.yaml")
            if args.checkout:
                # QA only: exercise unbundled code using the existing dependencies.
                overlay = root / "checkout.json"
                write(overlay, {"services": {"api": {"volumes": [
                    {"type": "bind", "source": str(ROOT / name), "target": "/opt/dsnnml/" + name, "read_only": True}
                    for name in ("dsnnml", "scripts")]}}})
                files.append(overlay)

            def compose(*cmd):
                return docker("compose", "-p", project, *(p for f in files for p in ("-f", str(f))), *cmd, env=env)

            api_url = f"http://127.0.0.1:{port}"
            try:
                compose("up", "-d", "--pull", "never", "--no-build")
                network = project + "_offline"
                docker("network", "connect", "--alias", "storage-test", network, cid)
                try:
                    wait_http(api_url + "/health")
                    with httpx.Client(base_url=api_url, timeout=60, trust_env=False) as api:
                        assert api.get("/jobs").status_code == 401
                        api.headers["Authorization"] = "Bearer " + token
                        if not args.retry_only and not args.rotate:
                            rows = [exercise(api, "cuda:0" if args.gpu else "cpu", component, uploader, audit)
                                    for component in ("LSTMBlackbox", "FieldSurrogate", "FieldChain")]
                            compose("restart", "api")
                            wait_http(api_url + "/health")
                            for body, job in rows:
                                replay = api.post("/production-orders", json=body).raise_for_status().json()
                                assert replay["job_id"] == job and replay["idempotent_replay"]
                            assert len(api.get("/jobs").json()["jobs"]) == len(rows)
                            print("restart + idempotent replay OK", flush=True)

                        def rotate(writer):
                            # Change only this test's short-lived session; never the frozen output profile.
                            compose("stop", "api")
                            (root / "backend.json").write_text(json.dumps(
                                dict(creds, writer=writer, api_token=token)), encoding="ascii")
                            compose("start", "api")
                            wait_http(api_url + "/health")

                        if args.rotate:
                            def namespaces():
                                return compose("exec", "-T", "api", "python", "-c",
                                    "import os;print([os.stat('/proc/self/ns/'+v).st_ino for v in ('pid','mnt')])")

                            def repair():
                                before = namespaces()
                                rotate(creds["writer"])
                                return before != namespaces()
                        else:
                            if not args.retry_only:
                                (root / "backend.json").write_text(json.dumps(
                                    dict(creds, writer=limited, api_token=token)), encoding="ascii")

                            def repair():
                                (root / "backend.json").write_text(json.dumps(
                                    dict(creds, api_token=token)), encoding="ascii")
                        exercise(api, "cuda:0" if args.gpu else "cpu", "LSTMBlackbox", uploader, audit,
                                 repair=repair)
                finally:
                    docker("network", "disconnect", network, cid)
            except Exception:
                print(compose("logs", "--tail", "12", "api")[-1300:])
                raise
            finally:
                compose("down", "--timeout", "15")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image", required=True)
    parser.add_argument("--gpu", action="store_true")
    parser.add_argument("--checkout", action="store_true")
    parser.add_argument("--retry-only", action="store_true")
    parser.add_argument("--rotate", action="store_true")
    run(parser.parse_args())
