from scripts.run_benchmark_validation_candidates import select_etth1_candidate


def test_etth1_ranks_in_physical_units_rmse_before_mae():
    rows = {"persistence": {"rmse": .6, "mae": .4}, "delta_lstm": {"rmse": .61, "mae": .38}}
    assert select_etth1_candidate(rows) == "persistence"
    rows["delta_lstm"]["rmse"] = .59
    assert select_etth1_candidate(rows) == "delta_lstm"


def test_etth1_retains_baseline_on_exact_tie():
    rows = {"persistence": {"rmse": .6, "mae": .4}, "delta_lstm": {"rmse": .6, "mae": .4}}
    assert select_etth1_candidate(rows) == "persistence"
