import shutil
import zipfile

import pytest

from scripts.audit_wheel_identity import audit


@pytest.fixture
def payload(tmp_path):
    source = tmp_path / "source"
    package = source / "dsnnml"
    package.mkdir(parents=True)
    (package / "__init__.py").write_bytes(b"# never imported\n")
    (package / "contract.json").write_bytes(b"{}")
    installed = tmp_path / "installed"
    shutil.copytree(source, installed)
    wheel = tmp_path / "test.whl"
    with zipfile.ZipFile(wheel, "w") as archive:
        archive.writestr("dsnnml/__init__.py", b"# never imported\n")
        archive.writestr("dsnnml/contract.json", b"{}")
    return source, wheel, installed


def test_identity_is_deterministic_and_does_not_claim_execution(payload):
    result = audit(*payload)
    assert result == audit(*payload)
    assert result["file_count"] == 2 and result["installed_checked"]
    assert not result["training_submitted"] and not result["tests_executed"]


@pytest.mark.parametrize("change", ["missing", "extra", "changed"])
def test_installed_inventory_must_match(payload, change):
    source, wheel, installed = payload
    target = installed / "dsnnml/contract.json"
    if change == "missing":
        target.unlink()
    elif change == "extra":
        (installed / "dsnnml/extra.py").write_bytes(b"")
    else:
        target.write_bytes(b"tampered")
    with pytest.raises(ValueError, match="installed identity mismatch"):
        audit(source, wheel, installed)


@pytest.mark.parametrize("name", ["dsnnml/extra.py", "../bad", "/bad", "C:/bad",
                                 "dsnnml/../bad", "dsnnml\\bad"])
def test_extra_or_unsafe_wheel_member_rejected(payload, name):
    source, wheel, installed = payload
    with zipfile.ZipFile(wheel, "a") as archive:
        archive.writestr(name, b"unexpected")
    with pytest.raises(ValueError):
        audit(source, wheel, installed)


def test_duplicate_wheel_member_rejected(payload):
    source, wheel, installed = payload
    with zipfile.ZipFile(wheel, "a") as archive:
        with pytest.warns(UserWarning):
            archive.writestr("dsnnml/contract.json", b"{}")
    with pytest.raises(ValueError, match="duplicate"):
        audit(source, wheel, installed)


def test_source_change_cannot_reuse_old_wheel(payload):
    source, wheel, installed = payload
    (source / "dsnnml/contract.json").write_bytes(b'{"new":1}')
    with pytest.raises(ValueError, match="wheel identity mismatch"):
        audit(source, wheel, installed)


def test_source_is_not_an_isolated_install(payload):
    source, wheel, _ = payload
    with pytest.raises(ValueError, match="must differ"):
        audit(source, wheel, source)
