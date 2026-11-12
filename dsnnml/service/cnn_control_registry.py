"""Immutable algorithm-owned policy bytes, NOT qualification or execution.

The configured root must be writable only by trusted service operators. This
store does not authenticate an operator or implement external asset approval.
Only a completed isolated probe may be published; every read rechecks bytes.
"""

import hashlib
import json
import os
import re
import tempfile
from pathlib import Path

from dsnnml.domain.cancellation import CancellationToken
from dsnnml.service.cnn_control_plan import CNNControlPlan, read_control_plan
from dsnnml.service.cnn_control_preview import MAX_POLICY_BYTES, preview_cnn_control_policy
from dsnnml.service.cnn_search_exit_evidence import _object, _read
from dsnnml.training.parameter_control import _real


class ControlRegistryError(ValueError):
    def __init__(self, code):
        self.code = code
        super().__init__(code)


def _json(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")


def _binding(value):
    # Qualification is independently revocable/versioned, never frozen into
    # weight identity. Budget and batch-size selections are also not policy ID.
    return {key: item for key, item in value["policy_reference"].items() if key != "qualification_version"}


def _identifier(binding):
    return "ctrl-" + hashlib.sha256(_json([binding["policy_id"], binding["policy_version"]])).hexdigest()


def _cancel(token):
    if token is not None:
        if not isinstance(token, CancellationToken):
            raise ControlRegistryError("invalid_registry_cancellation")
        token.raise_if_requested("control_registry_before_publish")


def _check_report(report, plan, value):
    expected = {"contract": "cnn-control-synthetic-probe-v1", "plan_sha256": plan.sha256,
                "policy_sha256": value["policy_reference"]["policy_sha256"], "training_ready": False,
                "qualified": False, "observation_kind": "synthetic_first_boundary"}
    if (type(report) is not dict or report.keys() != expected.keys() | {"request_sha256", "proposed_lr"}
            or any(type(report[key]) is not type(item) or report[key] != item for key, item in expected.items())
            or type(report["request_sha256"]) is not str
            or re.fullmatch("[0-9a-f]{64}", report["request_sha256"]) is None
            or not _real(report["proposed_lr"])
            or not value["initial"]["minimum"] <= report["proposed_lr"] <= value["initial"]["maximum"]):
        raise ControlRegistryError("invalid_registered_probe")


class CNNControlRegistry:
    def __init__(self, root):
        self.root = Path(root).absolute()
        self._check_root()

    def _check_root(self):
        if self.root.resolve() != self.root:
            raise ControlRegistryError("registry_root_redirected")

    def register(self, raw, plan, *, cancellation_token=None):
        """Publish once, or verify the identical existing binding without rewrite.

        The final pre-publish checkpoint is the cancellation cutoff: after
        atomic rename, later cancellation does not delete committed records.
        No record produced here grants qualification or training permission.
        """
        _cancel(cancellation_token)
        value = read_control_plan(plan)
        binding = _binding(value)
        if (type(raw) is not bytes or not 0 < len(raw) <= MAX_POLICY_BYTES
                or hashlib.sha256(raw).hexdigest() != binding["policy_sha256"]):
            raise ControlRegistryError("registry_bytes_mismatch")
        self._check_root()
        self.root.mkdir(parents=True, exist_ok=True)
        self._check_root()
        target = self.root / _identifier(binding)
        if target.exists():
            return self.inspect(plan)
        with tempfile.TemporaryDirectory(prefix=".pending-control-", dir=str(self.root)) as temporary:
            stage = Path(temporary)
            report = preview_cnn_control_policy(raw, plan, cancellation_token=cancellation_token,
                                               ownership_root=self.root / ".preview-owner")
            _check_report(report, plan, value)
            record = {"contract": "cnn-control-registry-v1", "binding": binding,
                      "source_plan": plan.canonical_json, "source_plan_sha256": plan.sha256,
                      "probe": report, "policy_size": len(raw), "qualified": False, "training_ready": False}
            record_bytes = _json(record)
            if len(record_bytes) > 512 * 1024:
                raise ControlRegistryError("registry_record_too_large")
            for name, data in (("policy.onnx", raw), ("record.json", record_bytes)):
                with (stage / name).open("xb") as stream:
                    stream.write(data)
                    stream.flush()
                    os.fsync(stream.fileno())
            self._check_root()
            _cancel(cancellation_token)
            try:
                # Nonempty destination directories cannot be replaced. A
                # concurrent winner is re-read, never overwritten or merged.
                os.rename(str(stage), str(target))
            except OSError:
                if not target.exists():
                    raise
                return self.inspect(plan)
        return self.inspect(plan)

    def inspect(self, plan):
        """Read only; expected identity is from a freshly revalidated plan.

        Returned bytes are an immutable snapshot, not an unchecked future path.
        A stored probe is historical compatibility evidence, not current trust.
        """
        value = read_control_plan(plan)
        binding = _binding(value)
        self._check_root()
        identifier = _identifier(binding)
        directory = self.root / identifier
        if directory.resolve(strict=True) != directory or not directory.is_dir():
            raise ControlRegistryError("registry_entry_redirected")
        record_raw = _read(directory / "record.json", 512 * 1024)
        try:
            record = json.loads(record_raw, object_pairs_hook=_object)
            if (type(record) is not dict or record.keys() != {
                    "contract", "binding", "source_plan", "source_plan_sha256", "probe", "policy_size",
                    "qualified", "training_ready"}
                    or record["contract"] != "cnn-control-registry-v1" or record["qualified"] is not False
                    or record["training_ready"] is not False):
                raise ControlRegistryError("invalid_registry_record")
            if record["binding"] != binding:
                raise ControlRegistryError("registry_version_conflict")
            source = CNNControlPlan(record["source_plan"], record["source_plan_sha256"])
            original = read_control_plan(source)
            if _binding(original) != binding:
                raise ControlRegistryError("invalid_registry_record")
            _check_report(record["probe"], source, original)
            raw = _read(directory / "policy.onnx", MAX_POLICY_BYTES)
            if (type(record["policy_size"]) is not int or record["policy_size"] != len(raw)
                    or hashlib.sha256(raw).hexdigest() != binding["policy_sha256"]):
                raise ControlRegistryError("registry_bytes_mismatch")
            if (_read(directory / "record.json", 512 * 1024) != record_raw
                    or _read(directory / "policy.onnx", MAX_POLICY_BYTES) != raw):
                raise ControlRegistryError("registry_changed_during_read")
        except ControlRegistryError:
            raise
        except (ValueError, TypeError, KeyError, AttributeError, OverflowError, RecursionError) as error:
            raise ControlRegistryError("invalid_registry_record") from error
        return {"registration_id": identifier, "binding": dict(binding), "policy_bytes": raw,
                "qualified": False, "training_ready": False}
