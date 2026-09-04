# tests/export/test_signing.py
"""模型数字签名单测（方案 5.3.7.4，SHA-256 + RSA）。"""

import pytest

from dsnnml.export.signing import ModelSigner, SignatureBundle, sha256_digest, sha256_file


class TestHashing:
    def test_digest_deterministic(self):
        assert sha256_digest(b"abc") == sha256_digest(b"abc")
        assert sha256_digest(b"abc") != sha256_digest(b"abd")

    def test_sha256_file(self, tmp_path):
        f = tmp_path / "m.bin"
        f.write_bytes(b"model-weights")
        assert sha256_file(f) == sha256_digest(b"model-weights")


class TestSignVerify:
    def test_sign_then_verify(self):
        signer = ModelSigner.generate(key_size=2048)
        data = b"onnx-model-bytes"
        bundle = signer.sign(data)
        assert isinstance(bundle, SignatureBundle)
        assert signer.verify(data, bundle)

    def test_tampered_data_fails(self):
        signer = ModelSigner.generate()
        bundle = signer.sign(b"original")
        assert not signer.verify(b"tampered", bundle)

    def test_wrong_key_fails(self):
        s1 = ModelSigner.generate()
        s2 = ModelSigner.generate()
        bundle = s1.sign(b"data")
        # 用另一把公钥验签应失败
        verifier = ModelSigner.from_public_pem(s2.public_pem())
        assert not verifier.verify(b"data", bundle)

    def test_public_pem_roundtrip_verifies(self):
        signer = ModelSigner.generate()
        data = b"deliverable.fmu"
        bundle = signer.sign(data)
        verifier = ModelSigner.from_public_pem(signer.public_pem())
        assert verifier.verify(data, bundle)

    def test_sign_file(self, tmp_path):
        signer = ModelSigner.generate()
        f = tmp_path / "model.onnx"
        f.write_bytes(b"\x00\x01\x02model")
        bundle = signer.sign_file(f)
        assert signer.verify_file(f, bundle)

    def test_sign_without_private_raises(self):
        signer = ModelSigner.from_public_pem(ModelSigner.generate().public_pem())
        with pytest.raises(ValueError, match="私钥"):
            signer.sign(b"data")


class TestBundleSerialization:
    def test_text_roundtrip(self):
        signer = ModelSigner.generate()
        bundle = signer.sign(b"x")
        text = bundle.to_text()
        restored = SignatureBundle.from_text(text)
        assert restored.digest == bundle.digest
        assert restored.signature_b64 == bundle.signature_b64
        assert signer.verify(b"x", restored)

    def test_bad_text_raises(self):
        with pytest.raises(ValueError, match="缺少"):
            SignatureBundle.from_text("garbage")
