"""Isolated SDK compatibility probe, NOT a MinIO or production acceptance test.

Uses synthetic credentials and a loopback-only HTTP fixture. Does not read jobs,
load models, contact a real bucket, authenticate signatures or validate TLS.
Install the candidate SDK in a separate environment before running this script.
"""

import argparse
import hashlib
import json
import platform
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from importlib.metadata import version
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

PAYLOAD = b"DSNNML storage compatibility probe\n"
VERSION = "fixed-version-1"


def probe():
    import boto3
    from botocore.config import Config
    from botocore.exceptions import ClientError

    observations = []
    uploaded = []

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def reply(self, status, data, **headers):
            self.send_response(status)
            self.send_header("Content-Length", str(len(data)))
            for name, value in headers.items():
                self.send_header(name, value)
            self.end_headers()
            self.wfile.write(data)

        def record(self):
            observations.append({"method": self.command,
                "signed": self.headers.get("Authorization", "").startswith("AWS4-HMAC-SHA256 "),
                "date_present": bool(self.headers.get("X-Amz-Date"))})

        def do_GET(self):
            self.record()
            parsed = urlsplit(self.path)
            if parsed.path != "/probe-bucket/input.bin" or parse_qs(parsed.query).get("versionId") != [VERSION]:
                self.reply(404, b"<Error><Code>NoSuchVersion</Code><Message>fixture version missing</Message></Error>")
                return
            self.reply(200, PAYLOAD, **{"x-amz-version-id": VERSION})

        def do_PUT(self):
            self.record()
            data = self.rfile.read(int(self.headers.get("Content-Length", "0")))
            if self.path != "/probe-bucket/output.bin" or self.headers.get("If-None-Match") != "*":
                self.reply(400, b"<Error><Code>InvalidRequest</Code></Error>")
                return
            if uploaded:
                self.reply(412, b"<Error><Code>PreconditionFailed</Code><Message>fixture exists</Message></Error>")
                return
            uploaded.append((data, self.headers.get("x-amz-meta-sha256")))
            self.reply(200, b"", **{"ETag": '"fixture-etag"', "x-amz-version-id": "published-version-1"})

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    client = boto3.client("s3", endpoint_url=f"http://127.0.0.1:{server.server_port}",
        region_name="us-east-1", aws_access_key_id="synthetic-probe-access",
        aws_secret_access_key="synthetic-probe-secret-not-a-credential",
        config=Config(signature_version="s3v4", proxies={}, connect_timeout=2, read_timeout=2,
                      retries={"max_attempts": 0}, s3={"addressing_style": "path"}))
    checks = []
    try:
        response = client.get_object(Bucket="probe-bucket", Key="input.bin", VersionId=VERSION)
        body = response["Body"]
        try:
            assert body.read(1024) == PAYLOAD
            assert body.read(1) == b""
        finally:
            body.close()
        assert response["VersionId"] == VERSION
        checks.append("version_pinned_get_and_response")
        try:
            client.get_object(Bucket="probe-bucket", Key="input.bin", VersionId="wrong-version")
            raise AssertionError("wrong version was accepted")
        except ClientError as exc:
            assert exc.response["Error"]["Code"] == "NoSuchVersion"
        checks.append("missing_version_is_error_no_latest_fallback")
        digest = hashlib.sha256(PAYLOAD).hexdigest()
        arguments = dict(Bucket="probe-bucket", Key="output.bin", Body=PAYLOAD,
                         Metadata={"sha256": digest}, IfNoneMatch="*")
        result = client.put_object(**arguments)
        assert result["VersionId"] == "published-version-1"
        assert uploaded == [(PAYLOAD, digest)]
        checks.append("conditional_put_metadata_and_version_receipt")
        try:
            client.put_object(**arguments)
            raise AssertionError("collision was accepted")
        except ClientError as exc:
            assert exc.response["ResponseMetadata"]["HTTPStatusCode"] == 412
        checks.append("collision_is_error_no_overwrite")
        assert len(observations) == 4 and all(v["signed"] and v["date_present"] for v in observations)
        checks.append("sigv4_headers_present_not_server_authenticated")
        url = client.generate_presigned_url("get_object", Params={"Bucket": "probe-bucket", "Key": "input.bin", "VersionId": VERSION}, ExpiresIn=60)
        assert parse_qs(urlsplit(url).query)["versionId"] == [VERSION]
        checks.append("presigned_get_keeps_version_not_logged")
    finally:
        client.close()
        server.shutdown()
        server.server_close()
        thread.join(3)
    return {"schema_version": "1.0", "scope": "sdk_loopback_compatibility_only", "python": platform.python_version(),
            "platform": platform.system(), "packages": {name: version(name) for name in
                ("boto3", "botocore", "s3transfer", "urllib3", "jmespath", "python-dateutil", "six")},
            "checks_passed": checks, "real_s3_verified": False, "production_approved": False,
            "limitations": ["No real MinIO, IAM, TLS, signature verification or persistence", "No multipart, cancellation, recovery, concurrency or algorithm integration", "Old package compatibility is not security support"]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report", required=True)
    args = parser.parse_args()
    path = Path(args.report)
    if path.exists():
        raise ValueError("existing probe report must be preserved")
    result = probe()
    with path.open("x", encoding="utf-8") as stream:
        json.dump(result, stream, ensure_ascii=False, indent=2)
        stream.write("\n")
    print(json.dumps(result, ensure_ascii=False))


if __name__ == "__main__":
    main()
