"""Maintainer command boundaries, without Docker, listeners or real stores."""
import sys

import pytest


@pytest.mark.parametrize("fault", [None, "create", "serve"])
def test_service_entry_always_closes_acquired_session(monkeypatch, fault):
    import uvicorn

    from dsnnml.service import app
    from scripts import maintainer_serve

    events = []
    application = object()

    class Session:
        def __init__(self, jobs, public, pin):
            events.append(("open", jobs, public, pin))

        def close(self):
            events.append(("close",))

    def create(**options):
        assert isinstance(options.pop("maintainer_session"), Session)
        assert options == {"jobs_dir": "fixture-jobs", "execution_mode": "process"}
        events.append(("create",))
        if fault == "create":
            raise RuntimeError("fixture-create")
        return application

    def run(value, **options):
        assert value is application
        assert options == {"host": "0.0.0.0", "port": 8123}
        events.append(("serve",))
        if fault == "serve":
            raise RuntimeError("fixture-serve")

    monkeypatch.setattr(maintainer_serve, "MaintainerSession", Session)
    monkeypatch.setattr(app, "create_app", create)
    monkeypatch.setattr(uvicorn, "run", run)
    monkeypatch.setattr(sys, "argv", ["maintainer-serve", "--pin", "fixture-pin", "--jobs", "fixture-jobs",
                                     "--public", "fixture-public", "--port", "8123", "--execution-mode", "process"])
    if fault:
        with pytest.raises(RuntimeError, match="fixture-" + fault):
            maintainer_serve.main()
    else:
        maintainer_serve.main()
    expected = [("open", "fixture-jobs", "fixture-public", "fixture-pin"), ("create",)]
    if fault != "create":
        expected.append(("serve",))
    assert events == expected + [("close",)]


@pytest.mark.parametrize("state", ["unregistered", "stopped"])
def test_stop_rejects_ineligible_state_before_external_operations(monkeypatch, tmp_path, state):
    from scripts import maintainer_container, maintainer_supervisor

    def forbidden(*args, **kwargs):
        pytest.fail("ineligible stop must not inspect Docker, write state or acquire store")

    for module, name in ((maintainer_container, "docker"), (maintainer_container, "verify"),
                         (maintainer_supervisor, "save"), (maintainer_supervisor, "store_lock")):
        monkeypatch.setattr(module, name, forbidden)
    observed = {"state": state}
    with pytest.raises(ValueError, match="no planned active service"):
        maintainer_supervisor.stop(tmp_path, observed)
    assert observed == {"state": state}
    assert not list(tmp_path.iterdir())


def test_stop_does_not_mutate_state_when_container_identity_is_unproven(monkeypatch, tmp_path):
    from scripts import maintainer_container, maintainer_supervisor

    def unproven(*args, **kwargs):
        raise ValueError("fixture-identity-unproven")

    def forbidden(*args, **kwargs):
        pytest.fail("unproven identity must not stop or write")

    monkeypatch.setattr(maintainer_container, "verify", unproven)
    monkeypatch.setattr(maintainer_container, "docker", forbidden)
    monkeypatch.setattr(maintainer_supervisor, "save", forbidden)
    monkeypatch.setattr(maintainer_supervisor, "store_lock", forbidden)
    observed = {"state": "active"}
    with pytest.raises(ValueError, match="fixture-identity-unproven"):
        maintainer_supervisor.stop(tmp_path, observed)
    assert observed == {"state": "active"}
    assert not list(tmp_path.iterdir())


def test_offline_entry_rejects_wrong_runtime_before_reading_delivery(monkeypatch):
    from scripts import offline_delivery_identity

    def forbidden(*args, **kwargs):
        pytest.fail("wrong runtime must not read delivery contents")

    monkeypatch.setattr(offline_delivery_identity, "verify", forbidden)
    monkeypatch.setattr(sys, "argv", ["offline-identity", "--manifest-sha256", "0" * 64,
                                     "--torch-version", "deliberately-wrong-fixture-version"])
    with pytest.raises(ValueError, match="installed origin or Python/torch identity differs"):
        offline_delivery_identity.main()
