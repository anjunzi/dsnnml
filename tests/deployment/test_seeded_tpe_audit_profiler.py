"""Public diagnostic CLI argument guards; no model, database or worker effects."""

import pytest

from scripts.profile_seeded_tpe_audit import main


@pytest.mark.parametrize("extra", [
    ["--mode", "training"],
    ["--mode", "root-failure", "--max-numerical-calls", "-1"],
    ["--mode", "completed", "--max-numerical-calls", "not-an-integer"],
    ["--mode", "completed", "--root-reservation-mode", "skip"],
    ["--mode", "completed", "--import-proof-mode", "skip"],
    ["--mode", "completed", "--history-reader-mode", "skip"],
    ["--mode", "root-failure", "--import-proof-mode", "guarded-experiment"],
    ["--mode", "root-failure", "--import-proof-mode", "full"],
    [],
])
def test_invalid_diagnostic_arguments_do_not_create_workspace(tmp_path, capsys, extra):
    with pytest.raises(SystemExit) as stopped:
        main(["--jobs-root", str(tmp_path / "absent"), "--run-id", "run", *extra])
    assert stopped.value.code == 2
    assert "error:" in capsys.readouterr().err
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize("existing", [False, True])
def test_short_budget_diagnostic_requires_opt_in_and_fresh_workspace(tmp_path, existing):
    from scripts.reproduce_seeded_tpe_short_budget import main as reproduce

    arguments = ["--new-workspace", str(tmp_path if existing else tmp_path / "absent")]
    if existing:
        arguments.append("--allow-minimal-cpu")
    with pytest.raises(SystemExit) as stopped:
        reproduce(arguments)
    assert stopped.value.code == 2
    assert not list(tmp_path.iterdir())
