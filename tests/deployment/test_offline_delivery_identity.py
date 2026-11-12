"""Image source and installed Python payload have deliberately different scopes."""
import hashlib
import json

import pytest


@pytest.mark.parametrize("fault", [None, "source_proto", "installed_py", "extra_installed", "manifest"])
def test_identity_binds_full_source_and_exact_installed_package(tmp_path, fault):
    from scripts.offline_delivery_identity import verify
    source, installed = tmp_path / "source", tmp_path / "installed/dsnnml"
    source.mkdir()
    installed.mkdir(parents=True)
    payload = {"dsnnml/__init__.py": b"# fixture", "dsnnml/data.json": b"{}",
               "dsnnml/template.txt": b"template", "dsnnml/interface.proto": b"schema",
               "dsnnml/README.md": b"source documentation"}
    for name, raw in payload.items():
        target = source / name
        target.parent.mkdir(exist_ok=True)
        target.write_bytes(raw)
        if target.suffix in {".py", ".json", ".txt"}:
            (installed / target.name).write_bytes(raw)
    manifest = source / "delivery-source-manifest.json"
    manifest.write_text(json.dumps(dict(files={n:hashlib.sha256(b).hexdigest() for n,b in payload.items()})))
    expected = hashlib.sha256(manifest.read_bytes()).hexdigest()
    if fault == "source_proto":
        (source / "dsnnml/interface.proto").unlink()
    elif fault == "installed_py":
        (installed / "__init__.py").write_text("# changed")
    elif fault == "extra_installed":
        (installed / "unexpected.py").write_text("# extra")
    elif fault == "manifest":
        manifest.write_text("{}")
    if fault is None:
        assert verify(source, installed, expected) == dict(source_files=5, installed_files=3)
    else:
        with pytest.raises((ValueError, OSError)):
            verify(source, installed, expected)
