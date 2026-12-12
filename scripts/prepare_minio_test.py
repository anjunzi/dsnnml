"""Generate fresh LOCAL TEST credentials/CA; no Docker or network operations.

Never use this self-signed CA or throwaway administrator identity in production.
The output must be a new directory outside source control (e.g. .artifact-work).
"""

import argparse
import ipaddress
import json
import secrets
from datetime import datetime, timedelta, timezone
from pathlib import Path

from cryptography import x509
from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric import rsa
from cryptography.x509.oid import NameOID


def prepare(output: Path, port: int):
    output.mkdir(mode=0o700)
    certs, credentials = output / "certs", output / "secrets"
    certs.mkdir(mode=0o700)
    credentials.mkdir(mode=0o700)
    key = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    subject = x509.Name([x509.NameAttribute(NameOID.COMMON_NAME, "DSNNML isolated MinIO test")])
    now = datetime.now(timezone.utc)
    cert = (x509.CertificateBuilder().subject_name(subject).issuer_name(subject)
            .public_key(key.public_key()).serial_number(x509.random_serial_number())
            .not_valid_before(now - timedelta(minutes=5)).not_valid_after(now + timedelta(days=7))
            .add_extension(x509.SubjectAlternativeName([
                x509.IPAddress(ipaddress.ip_address("127.0.0.1")), x509.DNSName("localhost")]), critical=False)
            .add_extension(x509.BasicConstraints(ca=True, path_length=None), critical=True)
            .sign(key, hashes.SHA256()))
    (certs / "public.crt").write_bytes(cert.public_bytes(serialization.Encoding.PEM))
    (certs / "private.key").write_bytes(key.private_bytes(
        serialization.Encoding.PEM, serialization.PrivateFormat.PKCS8, serialization.NoEncryption()))
    (credentials / "root-user").write_text("test-" + secrets.token_hex(10), encoding="ascii")
    (credentials / "root-password").write_text(secrets.token_urlsafe(40), encoding="ascii")
    for path in (certs / "private.key", credentials / "root-user", credentials / "root-password"):
        path.chmod(0o600)
    profile = {
        "name": "isolated-minio-20261123", "endpoint_url": f"https://127.0.0.1:{port}",
        "bucket": "dsnnml-acceptance-20261123", "read_prefixes": ["acceptance/"],
        "write_prefixes": ["acceptance/"], "ca_bundle": str((certs / "public.crt").resolve()),
    }
    (output / "profile.json").write_text(json.dumps(profile, indent=2), encoding="utf-8")
    print("Prepared local TEST profile and secrets; credential values are not printed.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--port", type=int, default=19443)
    args = parser.parse_args()
    if not 1024 <= args.port <= 65535:
        raise ValueError("port must be in 1024..65535")
    prepare(args.output.resolve(), args.port)


if __name__ == "__main__":
    main()
