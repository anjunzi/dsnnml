"""Synthetic bounded CNN search over an owned loopback HTTP service."""

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def verify(directory, device="cpu"):
    from scripts.generate_minimal_cnn_dataset import generate
    from scripts.verify_minimal_cnn_dataset import verify as verify_http

    directory = Path(directory).resolve()
    directory.mkdir(parents=True, exist_ok=False)
    report = {"status": "failed", "synthetic": True, "production_approved": False}
    try:
        files = generate(directory / "data")
        request = json.loads(files["request"].read_text(encoding="utf-8"))
        request["recipe_snapshot"]["nodes"][0]["parameters"]["hpo"] = {
            "search_space": {"lr": [0.001, 0.003]}, "max_trials": 2, "timeout_seconds": 120, "seed": 9}
        files["request"].write_text(json.dumps(request, indent=2), encoding="utf-8")
        result = verify_http(files["request"], directory / "jobs", 120, device, transport="http")
        card = json.loads((directory / "jobs" / result["job_id"] / "card.json").read_text(encoding="utf-8"))
        search = card["training"]["hpo"]
        assert len(search["trials"]) == 2 and search["test_used_for_selection"] is False
        best = min(search["trials"], key=lambda row: row["best_val_loss"])
        assert search["selected_trial"] == best["trial"]
        assert card["training"]["best_val_loss"] == best["best_val_loss"]
        journals = list((directory / "jobs" / result["job_id"] / "hpo").glob("*/search-state.json"))
        assert len(journals) == 1
        journal = json.loads(journals[0].read_text(encoding="utf-8"))
        assert journal["phase"] == "completed" and len(journal["trials"]) == 2
        assert journal["selected_trial"] == search["selected_trial"]
        assert journal["search_resume_supported"] is True
        assert all(row["checkpoint_pointer"]["checkpoint_bytes_revalidated"] for row in journal["trials"])
        report.update(status="succeeded", http=result, search=search, journal_verified=True)
    except Exception as error:
        report["error"] = {"type": type(error).__name__, "message": str(error)}
    (directory / "report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    report = verify(args.output_dir, args.device)
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0 if report["status"] == "succeeded" else 1


if __name__ == "__main__":
    raise SystemExit(main())
