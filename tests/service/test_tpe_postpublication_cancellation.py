"""Published artifacts do not themselves commit a successful Run."""

import os

import pytest

from dsnnml.domain.cancellation import CancellationRequested, CancellationToken
from dsnnml.service.tpe_completion import complete_tpe_run, load_completed_tpe_run
from dsnnml.service.tpe_stage_cancellation import (
    close_postpublication_cancellation,
    inspect_closed_postpublication_cancellation,
    inspect_postpublication_cancellation,
    require_published_before_completion,
)
from tests.service.test_cnn_progress_inspection import _files
from tests.service.test_tpe_retry_registration import child
from tests.service.test_tpe_root_dispatch import _setup


@pytest.mark.parametrize("fault", ["missing", "publishing", "failed", "unsettled", "authorized", "completed", "finalizing", "partial_files"])
def test_requires_committed_publication_without_run_success(tmp_path, fault):
    run = {"tpe_publication": {"phase": "published"}, "tpe_publication_settlement": {
        "phase": "published", "settlement_performed": True, "run_success_authorized": False}}
    require_published_before_completion(tmp_path, run)
    if fault == "missing":
        run.pop("tpe_publication_settlement")
    elif fault == "publishing":
        run["tpe_publication"]["phase"] = "publishing"
    elif fault == "failed":
        run["tpe_publication_settlement"]["phase"] = "failed"
    elif fault == "unsettled":
        run["tpe_publication_settlement"]["settlement_performed"] = False
    elif fault == "authorized":
        run["tpe_publication_settlement"]["run_success_authorized"] = True
    elif fault == "finalizing":
        run["tpe_finalization"] = {"phase": "finalizing"}
    elif fault == "partial_files":
        (tmp_path / "tpe-completion").mkdir()
    else:
        run["tpe_completion"] = {}
    with pytest.raises(ValueError, match="settled publication"):
        require_published_before_completion(tmp_path, run)


@pytest.mark.skipif(os.name != "nt", reason="Windows owned process supervision")
@pytest.mark.parametrize("kind", ["root", "training", "recovery", "unconfirmed", "success"])
def test_real_published_run_terminal_precedence(tmp_path, monkeypatch, kind):
    if kind == "training":
        from dsnnml.service.tpe_training_dispatch import execute_training_retry_delivery as execute
        from tests.service.test_tpe_training_dispatch import _source_and_retry

        repo, source_root, root = _source_and_retry(tmp_path)
    elif kind == "recovery":
        from dsnnml.service.tpe_delivery_dispatch import execute_delivery_retry as execute
        from tests.service.test_tpe_delivery_dispatch import _source_and_retry

        repo, source_root, root = _source_and_retry(tmp_path, monkeypatch)
    else:
        from dsnnml.service.tpe_root_dispatch import execute_root_delivery as execute

        repo, root = _setup(tmp_path)
    if kind in {"training", "recovery"}:
        source, source_files = repo.get_run_with_order(source_root.name), _files(source_root)
    execute(repo, tmp_path, root.name)
    if kind == "success":
        complete_tpe_run(repo, tmp_path, root.name)
        before, files = repo.get_run(root.name), _files(root)
        with pytest.raises(ValueError):
            close_postpublication_cancellation(repo, tmp_path, root.name, reason="late cancel")
        assert repo.get_run(root.name) == before and _files(root) == files
        load_completed_tpe_run(repo, tmp_path, root.name)
        return
    if kind == "unconfirmed":
        class StopBeforeCommit(CancellationToken):
            def raise_if_requested(self, safe_point=""):
                if safe_point == "tpe_completion_before_commit":
                    raise CancellationRequested("cancel before success commit", safe_point)

        with pytest.raises(CancellationRequested):
            complete_tpe_run(repo, tmp_path, root.name, cancellation_token=StopBeforeCommit())
        assert (root / "tpe-completion").is_dir()
        # Finalization now has its own protected cost/claim and dedicated close.
        # It must not be downgraded to an unstarted postpublication cancellation.
        from dsnnml.service.tpe_completion import close_tpe_finalization_failure

        before, files = repo.get_run(root.name), _files(root)
        with pytest.raises(ValueError):
            inspect_postpublication_cancellation(repo, tmp_path, root.name)
        with pytest.raises(ValueError):
            close_postpublication_cancellation(repo, tmp_path, root.name, reason="not an unstarted gap")
        assert repo.get_run(root.name) == before and _files(root) == files
        final, _ = close_tpe_finalization_failure(repo, tmp_path, root.name, error="cancel before success commit")
        assert final["status"] == "canceled" and final["tpe_finalization"] == before["tpe_finalization"]
        assert final["tpe_publication_settlement"] == before["tpe_publication_settlement"]
        assert final["tpe_finalization"]["charged_seconds"] >= final["tpe_publication_settlement"]["charged_seconds"]
        assert close_tpe_finalization_failure(repo, tmp_path, root.name, error="cancel before success commit") == (final, True)
        for path, content in files.items():
            if str(path).replace("\\", "/").endswith("status.json"):
                continue
            assert _files(root)[path] == content
        return
    before, files = repo.get_run(root.name), _files(root)
    proof = inspect_postpublication_cancellation(repo, tmp_path, root.name)
    final, reused = close_postpublication_cancellation(repo, tmp_path, root.name, reason="stop before Run success")
    assert not reused and final["status"] == "canceled"
    assert final["tpe_publication"] == before["tpe_publication"]
    assert final["tpe_publication_settlement"] == before["tpe_publication_settlement"]
    assert final["tpe_publication"]["phase"] == "published"
    closed = inspect_closed_postpublication_cancellation(repo, tmp_path, root.name)
    assert closed["bill_sha256"] == proof["bill_sha256"]
    assert closed["charged_seconds"] == proof["charged_seconds"]
    assert close_postpublication_cancellation(repo, tmp_path, root.name, reason="stop before Run success") == (final, True)
    for operation in (complete_tpe_run, load_completed_tpe_run):
        with pytest.raises(ValueError):
            operation(repo, tmp_path, root.name)
    canceled = repo.get_run_with_order(root.name)
    with pytest.raises(ValueError):
        repo.reserve_retry(source=canceled, initial_run=child(canceled, "forbidden-retry"))
    after = _files(root)
    for path, content in files.items():
        if str(path).replace("\\", "/").endswith("status.json"):
            continue
        assert after[path] == content
    if kind in {"training", "recovery"}:
        assert repo.get_run_with_order(source_root.name) == source and _files(source_root) == source_files
