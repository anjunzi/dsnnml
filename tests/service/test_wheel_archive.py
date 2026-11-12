import base64
import csv
import hashlib
import io
import zipfile

import pytest

from dsnnml.service.wheelhouse import build_wheelhouse_manifest


def write_wheel(path, name="demo", version="1.0", *, bad_hash=False, metadata_name=None,
                tags="py3-none-any", requires_dist=(), requires_python=None, provides_extra=()):
    directory = "{}-{}.dist-info".format(name.replace("-", "_"), version)
    payloads = {
        name.replace("-", "_") + "/__init__.py": b"# fixture only\n",
        directory + "/METADATA": (
            f"Metadata-Version: 2.1\nName: {metadata_name or name}\nVersion: {version}\n"
            + "".join("Requires-Dist: " + value + "\n" for value in requires_dist)
            + ("Requires-Python: " + requires_python + "\n" if requires_python else "")
            + "".join("Provides-Extra: " + value + "\n" for value in provides_extra)).encode(),
        directory + "/WHEEL": (
            f"Wheel-Version: 1.0\nRoot-Is-Purelib: true\nTag: {tags}\n").encode(),
    }
    rows = []
    for key, value in payloads.items():
        digest = base64.urlsafe_b64encode(hashlib.sha256(value).digest()).rstrip(b"=").decode()
        rows.append([key, "sha256=" + ("bad" if bad_hash else digest), str(len(value))])
    record = directory + "/RECORD"
    rows.append([record, "", ""])
    stream = io.StringIO()
    csv.writer(stream).writerows(rows)
    payloads[record] = stream.getvalue().encode()
    with zipfile.ZipFile(path, "w") as archive:
        for key, value in payloads.items():
            archive.writestr(key, value)


def manifest(tmp_path):
    lock = tmp_path.parent / (tmp_path.name + ".lock")
    lock.write_text("demo==1.0\n", encoding="utf-8")
    return build_wheelhouse_manifest(output_dir=tmp_path, lock_file=lock,
                                    expected={"demo": "1.0"})


def test_plain_text_with_wheel_filename_is_not_a_deliverable(tmp_path):
    (tmp_path / "demo-1.0-py3-none-any.whl").write_bytes(b"not an archive")
    with pytest.raises(ValueError, match="wheel archive"):
        manifest(tmp_path)


@pytest.mark.parametrize("kwargs", [{"bad_hash": True}, {"metadata_name": "impostor"}])
def test_invalid_internal_identity_or_record_rejected(tmp_path, kwargs):
    write_wheel(tmp_path / "demo-1.0-py3-none-any.whl", **kwargs)
    with pytest.raises(ValueError):
        manifest(tmp_path)


def test_minimal_valid_wheel_is_accepted(tmp_path):
    write_wheel(tmp_path / "demo-1.0-py3-none-any.whl")
    assert manifest(tmp_path)["file_count"] == 1


def test_internal_platform_tag_cannot_disagree_with_filename(tmp_path):
    write_wheel(tmp_path / "demo-1.0-py3-none-any.whl", tags="cp39-cp39-win_amd64")
    with pytest.raises(ValueError, match="tags"):
        manifest(tmp_path)


@pytest.mark.parametrize("member", ["../escape", "/absolute", "demo\\escape", "C:/escape",
                                  "demo/unrecorded.py", "other-1.0.dist-info/METADATA"])
def test_unrecorded_or_unsafe_members_are_rejected(tmp_path, member):
    path = tmp_path / "demo-1.0-py3-none-any.whl"
    write_wheel(path)
    with zipfile.ZipFile(path, "a") as archive:
        archive.writestr(member, b"untrusted")
    with pytest.raises(ValueError):
        manifest(tmp_path)


def test_duplicate_member_rejected(tmp_path):
    path = tmp_path / "demo-1.0-py3-none-any.whl"
    write_wheel(path)
    with zipfile.ZipFile(path, "a") as archive:
        with pytest.warns(UserWarning):
            archive.writestr("demo/__init__.py", b"shadow")
    with pytest.raises(ValueError, match="duplicate"):
        manifest(tmp_path)


def test_link_member_rejected_without_extraction(tmp_path):
    path = tmp_path / "demo-1.0-py3-none-any.whl"
    write_wheel(path)
    info = zipfile.ZipInfo("demo/link")
    info.create_system = 3
    info.external_attr = 0o120777 << 16
    with zipfile.ZipFile(path, "a") as archive:
        archive.writestr(info, b"/outside")
    with pytest.raises(ValueError, match="unsafe"):
        manifest(tmp_path)
