"""Host-private planned-maintenance fence, not artifact isolation authority.

All calls run under the supervisor's operation lock. A registered service use
spans the whole container lifetime (including its requests and descendants).
External SDK/host readers are NOT certified by this first integration.
"""
import re
from pathlib import Path

from dsnnml.service.maintainer_protocol import digest

CONTRACT = "maintainer-use-fence-v1"


def storage_identity(jobs):
    path = Path(jobs)
    if path.resolve() != path or not path.is_dir():
        raise ValueError("maintenance task storage redirected or missing")
    info = path.stat()
    return dict(device=info.st_dev, inode=info.st_ino)


def initialize(jobs):
    return dict(contract=CONTRACT, storage=storage_identity(jobs), uses=[], fence=None,
                generation=0, request_ids=[])


def contract(state):
    value = state.get("maintenance")
    if value is None:
        raise ValueError("maintenance requires fresh explicit enrollment; no historical adoption")
    if (type(value) is not dict or set(value) != {"contract", "storage", "uses", "fence", "generation", "request_ids"}
            or value["contract"] != CONTRACT or value["storage"] != storage_identity(state["jobs"])
            or type(value["generation"]) is not int or not 0 <= value["generation"] <= 64
            or type(value["uses"]) is not list or len(value["uses"]) > 64
            or type(value["request_ids"]) is not list or len(value["request_ids"]) != value["generation"]
            or any(type(x) is not str or not re.fullmatch(r"[A-Za-z0-9_-]{1,64}", x) for x in value["request_ids"])
            or len(set(value["request_ids"])) != len(value["request_ids"])):
        raise ValueError("maintenance registry invalid or storage identity changed")
    for number, use in enumerate(value["uses"], 1):
        if (type(use) is not dict or set(use) != {"generation", "state", "launch_sha256"}
                or type(use["generation"]) is not int or use["generation"] != number
                or use["state"] not in {"reserved", "active", "stopped"}
                or (use["state"] == "reserved" and use["launch_sha256"] is not None)
                or (use["state"] != "reserved" and (type(use["launch_sha256"]) is not str
                    or not re.fullmatch(r"[0-9a-f]{64}", use["launch_sha256"])))):
            raise ValueError("maintenance service use registry invalid")
    fence = value["fence"]
    if fence is None:
        if value["generation"]:
            raise ValueError("maintenance fence missing")
    elif (type(fence) is not dict or set(fence) != {"request_id", "generation", "state", "binding"}
            or fence["state"] not in {"held", "released"}
            or type(fence["generation"]) is not int or fence["generation"] != value["generation"]
            or not value["request_ids"] or fence["request_id"] != value["request_ids"][-1]
            or type(fence["binding"]) is not str or not re.fullmatch(r"[0-9a-f]{64}", fence["binding"])):
        raise ValueError("maintenance fence invalid")
    return value


def require_start_allowed(state):
    if "maintenance" not in state:
        return  # Legacy non-maintenance stores keep their original start rules.
    value = contract(state)
    if value["fence"] and value["fence"]["state"] == "held":
        raise ValueError("maintenance fence is held; planned start refused")
    if any(use["state"] != "stopped" for use in value["uses"]):
        raise ValueError("maintenance registered use has not stopped")
    if len(value["uses"]) != state["generation"]:
        raise ValueError("maintenance service generation mismatch")


def reserve_service(state):
    if "maintenance" in state:
        value = contract(state)
        if len(value["uses"]) + 1 != state["generation"]:
            raise ValueError("maintenance service reservation mismatch")
        value["uses"].append(dict(generation=state["generation"], state="reserved", launch_sha256=None))


def record_service(state, status):
    if "maintenance" not in state:
        return
    value = contract(state)
    if not value["uses"] or value["uses"][-1]["generation"] != state["generation"]:
        raise ValueError("maintenance service registration missing")
    use = value["uses"][-1]
    identity = digest(state["launch"])
    if (status == "active" and use["state"] != "reserved"
            or status == "stopped" and (use["state"] != "active" or use["launch_sha256"] != identity)):
        raise ValueError("maintenance service identity or state changed")
    use.update(state=status, launch_sha256=identity)


def report(state):
    value = contract(state)
    fence = value["fence"]
    return dict(contract=CONTRACT, fence=None if fence is None else
                {key: fence[key] for key in ("request_id", "generation", "state")},
                uses=[{key: use[key] for key in ("generation", "state")} for use in value["uses"]],
                coverage_complete=False, isolation_allowed=False, recovery_authorized=False,
                pending_scopes=["external_sdk_and_host_readers", "all_access_entry_coordination",
                                "reference_and_retention_revalidation", "artifact_isolation"])


def transition(root, state, request_id, *, generation=None):
    from scripts.maintainer_container import exclusive, verify
    from scripts.maintainer_supervisor import save, store_lock

    value = contract(state)
    if type(request_id) is not str or not re.fullmatch(r"[A-Za-z0-9_-]{1,64}", request_id):
        raise ValueError("maintenance request identity invalid")
    if (state["state"] != "stopped" or not state["launch"] or not value["uses"]
            or any(use["state"] != "stopped" for use in value["uses"])
            or value["uses"][-1]["generation"] != state["generation"]
            or value["uses"][-1]["launch_sha256"] != digest(state["launch"])):
        raise ValueError("maintenance requires a planned stopped service and settled uses")
    lock = store_lock(state)
    try:
        current = verify(state, root, running=False)
        if current["State"]["StartedAt"] != state["launch"]["started_at"]:
            raise ValueError("maintenance stopped instance changed")
        exclusive(state["target"], state["jobs"], include_readers=True)
        binding = digest(dict(store_id=state["store_id"], target=state["target"],
                              launch=state["launch"], storage=value["storage"]))
        fence = value["fence"]
        if generation is not None:
            if (type(generation) is not int or not fence or fence["request_id"] != request_id
                    or fence["generation"] != generation or fence["binding"] != binding):
                raise ValueError("maintenance release identity mismatch")
            if fence["state"] != "released":
                fence["state"] = "released"
                save(root, state)
        elif fence and fence["state"] == "held":
            if fence["request_id"] != request_id or fence["binding"] != binding:
                raise ValueError("maintenance fence already held for another identity")
        else:
            if request_id in value["request_ids"] or value["generation"] >= 64:
                raise ValueError("maintenance request replay or generation limit")
            value["generation"] += 1
            value["request_ids"].append(request_id)
            value["fence"] = dict(request_id=request_id, generation=value["generation"],
                                  state="held", binding=binding)
            save(root, state)
        return report(state)
    finally:
        lock.close()
