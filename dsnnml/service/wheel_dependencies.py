"""Check runtime closure from verified wheel metadata, never installed packages."""

from packaging.requirements import Requirement
from packaging.specifiers import SpecifierSet
from packaging.utils import canonicalize_name


def verify_dependency_closure(metadata, versions, *, python_version):
    environment = dict(implementation_name="cpython", implementation_version=python_version,
        os_name="posix", platform_machine="x86_64", platform_python_implementation="CPython",
        platform_release="", platform_system="Linux", platform_version="",
        python_full_version=python_version, python_version=".".join(python_version.split(".")[:2]),
        sys_platform="linux")
    requirements = {}
    for parent, headers in metadata.items():
        python_specs = headers.get_all("Requires-Python", [])
        if len(python_specs) > 1 or any(python_version not in SpecifierSet(spec) for spec in python_specs):
            raise ValueError("Requires-Python incompatible with target: " + parent)
        requirements[parent] = [Requirement(value) for value in headers.get_all("Requires-Dist", [])]
        for requirement in requirements[parent]:
            if requirement.url is not None:
                raise ValueError("direct URL dependencies are not permitted: " + parent)
    pending = [(name, "") for name in metadata]
    visited = set()
    while pending:
        parent, extra = pending.pop()
        if (parent, extra) in visited:
            continue
        visited.add((parent, extra))
        for requirement in requirements[parent]:
            if requirement.marker:
                # A generic Linux profile does not identify a kernel release.
                if any(key in str(requirement.marker) for key in ("platform_release", "platform_version")):
                    raise ValueError("dependency marker requires an unbound target kernel: " + parent)
                if not requirement.marker.evaluate(dict(environment, extra=extra)):
                    continue
            name = canonicalize_name(requirement.name)
            if name not in versions:
                raise ValueError(f"missing dependency {name} required by {parent}")
            if versions[name] not in requirement.specifier:
                raise ValueError(f"dependency version conflict: {parent} requires {requirement}")
            declared = {canonicalize_name(value) for value in metadata[name].get_all("Provides-Extra", [])}
            if {canonicalize_name(value) for value in requirement.extras} - declared:
                raise ValueError("undeclared extra required by " + parent)
            pending.extend((name, canonicalize_name(value)) for value in requirement.extras)
