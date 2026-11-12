"""Verify OCI docker-save bytes and exact tag roots without a Docker daemon."""
import hashlib
import json
from pathlib import PurePosixPath
import re
import tarfile


def verify_archive(path, images):
    expected = {v["tag"]: v["image_id"] for v in images.values()}
    if not expected or len(expected) != len(images):
        raise ValueError("duplicate/empty image tags")
    with tarfile.open(path, "r:") as archive:
        members = archive.getmembers()
        if len({m.name.casefold() for m in members}) != len(members):
            raise ValueError("duplicate tar entries")
        for entry in members:
            if (not (entry.isfile() or entry.isdir()) or PurePosixPath(entry.name).is_absolute()
                    or ".." in PurePosixPath(entry.name).parts or "\\" in entry.name or ":" in entry.name):
                raise ValueError("unsafe tar entry")
        files = {m.name: m for m in members if m.isfile()}
        sizes = {}
        for name, entry in files.items():
            if name.startswith("blobs/"):
                if not re.fullmatch(r"blobs/sha256/[0-9a-f]{64}", name):
                    raise ValueError("unsupported content address")
                value = hashlib.sha256()
                with archive.extractfile(entry) as stream:
                    for block in iter(lambda: stream.read(1024 * 1024), b""):
                        value.update(block)
                if value.hexdigest() != name.split("/")[-1]:
                    raise ValueError("archive blob digest differs")
                sizes["sha256:" + value.hexdigest()] = entry.size

        def read(name):
            if files[name].size > 16 * 1024 * 1024:
                raise ValueError("archive metadata exceeds bound")
            return json.load(archive.extractfile(files[name]))

        roots = read("index.json")["manifests"]
        observed, visited, root_config = {}, set(), {}
        for root in roots:
            name = root.get("annotations", {}).get("io.containerd.image.name")
            if name and name.startswith("docker.io/library/"):
                name = name[len("docker.io/library/"):]
            if name not in expected or name in observed or expected[name] != root["digest"]:
                raise ValueError("archive tag/root identity differs")
            observed[name] = root["digest"]
            pending, per_root, configs = [root], set(), {}
            while pending:
                desc = pending.pop()
                digest = desc["digest"]
                if sizes.get(digest) != desc["size"]:
                    raise ValueError("archive reference missing or size differs")
                if digest in per_root:
                    continue
                per_root.add(digest)
                media = desc["mediaType"]
                if media in {"application/vnd.oci.image.index.v1+json", "application/vnd.docker.distribution.manifest.list.v2+json"}:
                    pending.extend(read("blobs/sha256/" + digest[7:])["manifests"])
                elif media in {"application/vnd.oci.image.manifest.v1+json", "application/vnd.docker.distribution.manifest.v2+json"}:
                    obj = read("blobs/sha256/" + digest[7:])
                    pending.extend([obj["config"]] + obj["layers"])
                    config_name = "blobs/sha256/" + obj["config"]["digest"][7:]
                    configuration = read(config_name)
                    if configuration.get("os") == "linux" and configuration.get("architecture") == "amd64":
                        configs[config_name] = ["blobs/sha256/" + v["digest"][7:] for v in obj["layers"]]
            visited.update(per_root)
            root_config[name] = configs
        if observed != expected:
            raise ValueError("archive image set differs")
        legacy_tags = set()
        for entry in read("manifest.json"):
            if entry["Config"] not in files or any(layer not in files for layer in entry["Layers"]):
                raise ValueError("Docker manifest references missing files")
            for tag in entry["RepoTags"]:
                if tag in legacy_tags or tag not in root_config or entry["Config"] not in root_config[tag]:
                    raise ValueError("Docker tag/config association differs")
                if entry["Layers"] != root_config[tag][entry["Config"]]:
                    raise ValueError("Docker layer sequence differs from OCI image")
                legacy_tags.add(tag)
        if legacy_tags != set(expected):
            raise ValueError("Docker manifest tags differ")
    return dict(verified_blobs=len(sizes), referenced_blobs=len(visited), all_references_present=True)
