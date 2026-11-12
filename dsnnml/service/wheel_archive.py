"""Validate wheel payload identity before accepting it into a delivery manifest."""

import base64
import csv
import hashlib
import io
import zipfile
from email.parser import Parser

from packaging.tags import parse_tag
from packaging.utils import canonicalize_name, parse_wheel_filename
from packaging.version import Version


def verify_archive(path, distribution, version):
    """Read only; no extraction, imports, installation or trust in filenames alone."""
    filename_name, filename_version, _, tags = parse_wheel_filename(path.name)
    if filename_name != distribution or filename_version != Version(version):
        raise ValueError("wheel archive filename identity mismatch")
    try:
        with zipfile.ZipFile(path) as archive:
            return _verify(archive, distribution, version, tags)
    except (zipfile.BadZipFile, UnicodeError, csv.Error, KeyError) as exc:
        raise ValueError("invalid wheel archive: " + path.name) from exc


def _verify(archive, distribution, version, tags):
    infos = archive.infolist()
    names = [item.filename for item in infos]
    if len(names) != len(set(names)):
        raise ValueError("wheel archive contains duplicate members")
    for item in infos:
        name = item.filename
        if ("\\" in name or name.startswith("/") or
                any(part in {"", ".", ".."} or ":" in part
                    for part in name.rstrip("/").split("/")) or
                (item.external_attr >> 16) & 0o170000 == 0o120000):
            raise ValueError("wheel archive contains unsafe member")
    files = {item.filename: item for item in infos if not item.is_dir()}
    metadata_names = [name for name in files
                      if name.count("/") == 1 and name.endswith(".dist-info/METADATA")]
    if len(metadata_names) != 1:
        raise ValueError("wheel archive must contain one distribution metadata")
    metadata_name = metadata_names[0]
    directory = metadata_name.rsplit("/", 1)[0]
    expected_directory = "{}-{}.dist-info".format(distribution.replace("-", "_"), version)
    if directory.lower() != expected_directory.lower():
        raise ValueError("wheel archive dist-info identity mismatch")

    def text(name):
        if files[name].file_size > 16 * 1024 * 1024:
            raise ValueError("wheel archive metadata exceeds verification limit")
        return archive.read(name).decode("utf-8")

    metadata = Parser().parsestr(text(metadata_name))
    if (len(metadata.get_all("Name", [])) != 1 or
            len(metadata.get_all("Version", [])) != 1 or
            canonicalize_name(metadata["Name"]) != distribution or
            Version(metadata["Version"]) != Version(version)):
        raise ValueError("wheel archive metadata identity mismatch")
    wheel = Parser().parsestr(text(directory + "/WHEEL"))
    if wheel.get_all("Wheel-Version") != ["1.0"]:
        raise ValueError("unsupported wheel archive format")
    if wheel.get_all("Root-Is-Purelib") not in (["true"], ["false"]):
        raise ValueError("invalid wheel archive installation scheme")
    declared_tags = set()
    for tag in wheel.get_all("Tag", []):
        declared_tags.update(parse_tag(tag))
    if declared_tags != tags:
        raise ValueError("wheel archive tags disagree with filename")
    record_name = directory + "/RECORD"
    rows = list(csv.reader(io.StringIO(text(record_name))))
    records = {}
    for row in rows:
        if len(row) != 3 or row[0] in records:
            raise ValueError("invalid wheel archive RECORD rows")
        records[row[0]] = row[1:]
    # Wheel signatures are intentionally outside RECORD, not an authenticity proof.
    signatures = {directory + "/RECORD.jws", directory + "/RECORD.p7s"}
    if set(records) != set(files) - (set(files) & signatures):
        raise ValueError("wheel archive RECORD inventory mismatch")
    for name, (encoded, size) in records.items():
        if name == record_name:
            if encoded or size:
                raise ValueError("wheel archive RECORD must not hash itself")
            continue
        if not size.isdigit() or int(size) != files[name].file_size:
            raise ValueError("wheel archive RECORD size mismatch")
        algorithm, separator, expected = encoded.partition("=")
        if not separator or algorithm not in {"sha256", "sha384", "sha512"}:
            raise ValueError("wheel archive RECORD requires a supported strong hash")
        digest = hashlib.new(algorithm)
        with archive.open(name) as stream:
            for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                digest.update(chunk)
        actual = base64.urlsafe_b64encode(digest.digest()).rstrip(b"=").decode("ascii")
        if actual != expected:
            raise ValueError("wheel archive RECORD hash mismatch")
    return metadata
