# dsnnml/export/signing.py
"""模型数字签名 —— SHA-256 + RSA 完整性保护（方案 5.3.7.4）。

对模型文件（ONNX/FMU/权重）做数字签名，确保交付物未被篡改：
  签名：对内容 SHA-256 摘要用 RSA 私钥签名 → `.sig`（base64）；
  验证：用 RSA 公钥验签 + 比对 SHA-256 摘要。
私钥签名方持有，公钥随交付物分发。无私钥时可仅用 `sha256_digest` 做哈希校验。
"""

from __future__ import annotations

import base64
import hashlib
import typing as _typing
from dataclasses import dataclass
from pathlib import Path

from cryptography.exceptions import InvalidSignature
from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric import padding, rsa


def sha256_digest(data: bytes) -> str:
    """内容 SHA-256 十六进制摘要。"""
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: _typing.Union[str, Path], chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(chunk), b""):
            h.update(block)
    return h.hexdigest()


@dataclass
class SignatureBundle:
    digest: str                              # SHA-256 十六进制
    signature_b64: str                       # RSA 签名（base64）

    def to_text(self) -> str:
        return f"sha256:{self.digest}\nrsa-sig:{self.signature_b64}\n"

    @classmethod
    def from_text(cls, text: str) -> SignatureBundle:
        d, s = "", ""
        for line in text.splitlines():
            if line.startswith("sha256:"):
                d = line[len("sha256:"):].strip()
            elif line.startswith("rsa-sig:"):
                s = line[len("rsa-sig:"):].strip()
        if not d or not s:
            raise ValueError("签名文本缺少 sha256/rsa-sig 字段")
        return cls(digest=d, signature_b64=s)


class ModelSigner:
    """RSA 模型签名/验签。`generate_keypair` 造密钥；签名持私钥、验签用公钥。"""

    def __init__(self, private_key=None, public_key=None):
        self._priv = private_key
        self._pub = public_key or (private_key.public_key() if private_key else None)

    @classmethod
    def generate(cls, key_size: int = 2048) -> ModelSigner:
        priv = rsa.generate_private_key(public_exponent=65537, key_size=key_size)
        return cls(private_key=priv)

    # ── 签名 ─────────────────────────────────────────────────────
    def sign(self, data: bytes) -> SignatureBundle:
        if self._priv is None:
            raise ValueError("缺少私钥，无法签名")
        sig = self._priv.sign(
            data,
            padding.PSS(mgf=padding.MGF1(hashes.SHA256()),
                        salt_length=padding.PSS.MAX_LENGTH),
            hashes.SHA256(),
        )
        return SignatureBundle(digest=sha256_digest(data),
                               signature_b64=base64.b64encode(sig).decode())

    def sign_file(self, path: _typing.Union[str, Path]) -> SignatureBundle:
        return self.sign(Path(path).read_bytes())

    # ── 验签 ─────────────────────────────────────────────────────
    def verify(self, data: bytes, bundle: SignatureBundle) -> bool:
        if self._pub is None:
            raise ValueError("缺少公钥，无法验签")
        if sha256_digest(data) != bundle.digest:           # 先比摘要（快速失败）
            return False
        try:
            self._pub.verify(
                base64.b64decode(bundle.signature_b64), data,
                padding.PSS(mgf=padding.MGF1(hashes.SHA256()),
                            salt_length=padding.PSS.MAX_LENGTH),
                hashes.SHA256(),
            )
            return True
        except InvalidSignature:
            return False

    def verify_file(self, path: _typing.Union[str, Path], bundle: SignatureBundle) -> bool:
        return self.verify(Path(path).read_bytes(), bundle)

    # ── 密钥序列化（PEM）─────────────────────────────────────────
    def public_pem(self) -> bytes:
        return self._pub.public_bytes(
            serialization.Encoding.PEM,
            serialization.PublicFormat.SubjectPublicKeyInfo,
        )

    @classmethod
    def from_public_pem(cls, pem: bytes) -> ModelSigner:
        return cls(public_key=serialization.load_pem_public_key(pem))
