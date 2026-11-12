"""Read-only maintainer qualification allowlist; never trusts request approval.

The path is a trusted service configuration, NOT a client-selectable file.
Operators must protect it with filesystem permissions and replace it atomically.
No enrollment/approval/revocation write API is provided here.
"""

import hashlib
import json
from pathlib import Path

from dsnnml.service.cnn_control_plan import read_control_plan, validate_policy_reference
from dsnnml.service.cnn_search_exit_evidence import _object, _read

MAX_QUALIFICATION_BYTES = 256 * 1024


class ControlQualificationError(ValueError):
    def __init__(self, code):
        self.code = code
        super().__init__(code)


class MaintainerControlQualifications:
    def __init__(self, path):
        self.path = Path(path).absolute()

    def inspect(self, plan):
        """Re-read current trust on every call. No cache or sticky approved bit.

        A receipt is a point-in-time observation, not a launch permit. The
        eventual execution admission must recheck after queueing/restarting.
        """
        reference = read_control_plan(plan)["policy_reference"]
        try:
            raw = _read(self.path, MAX_QUALIFICATION_BYTES)
            value = json.loads(raw, object_pairs_hook=_object)
            if (type(value) is not dict or value.keys() != {"contract", "revision", "policies"}
                    or value["contract"] != "cnn-control-maintainer-qualifications-v1"
                    or type(value["revision"]) is not str or not 0 < len(value["revision"]) <= 128
                    or not value["revision"].strip() or value["revision"] != value["revision"].strip()
                    or type(value["policies"]) is not list or len(value["policies"]) > 256):
                raise ValueError("invalid qualification manifest")
            records = {}
            for record in value["policies"]:
                if type(record) is not dict or record.keys() != reference.keys() | {"status"}:
                    raise ValueError("invalid qualification fields")
                identity = {key: record[key] for key in reference}
                validate_policy_reference(identity)
                if type(record["status"]) is not str or record["status"] not in ("approved", "revoked"):
                    raise ValueError("invalid qualification status")
                key = (record["policy_id"], record["policy_version"], record["qualification_version"])
                if key in records:
                    raise ValueError("ambiguous qualification")
                records[key] = record
            selected = records.get((reference["policy_id"], reference["policy_version"],
                                    reference["qualification_version"]))
            if _read(self.path, MAX_QUALIFICATION_BYTES) != raw:
                raise ControlQualificationError("qualification_changed_during_read")
        except ControlQualificationError:
            raise
        except (OSError, ValueError, TypeError, KeyError, RecursionError) as error:
            raise ControlQualificationError("qualification_source_invalid") from error
        if selected is None:
            raise ControlQualificationError("qualification_not_found")
        if any(selected[key] != item for key, item in reference.items()):
            raise ControlQualificationError("qualification_binding_mismatch")
        if selected["status"] != "approved":
            raise ControlQualificationError("qualification_revoked")
        return {"manifest_sha256": hashlib.sha256(raw).hexdigest(), "revision": value["revision"],
                "reference": dict(reference), "qualified": True, "training_ready": False}


def inspect_qualified_control_policy(registry, qualifications, plan):
    """Revalidate registered byte snapshot AND current independently owned trust.

    Does not load ONNX or reserve a budget. The returned snapshot cannot confer
    training readiness; the public execution pipeline remains unopened.
    """
    registered = registry.inspect(plan)
    qualification = qualifications.inspect(plan)
    return {**registered, "qualified": True, "qualification": qualification, "training_ready": False}
