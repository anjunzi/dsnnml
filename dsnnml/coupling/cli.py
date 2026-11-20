"""CLI for a trusted, version-fixed external steady-model registry."""
import argparse
import json
from pathlib import Path


def main(argv=None):
    parser = argparse.ArgumentParser(description="DSNNML steady coupling; no automatic ROM replacement")
    parser.add_argument("action", choices=["check-registration", "preflight", "solve", "serve"])
    parser.add_argument("--registry", type=Path, required=True)
    parser.add_argument("--evidence-dir", type=Path)
    parser.add_argument("--group")
    parser.add_argument("--initial-state", type=Path)
    parser.add_argument("--idempotency-key")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8081)
    args = parser.parse_args(argv)
    config = json.loads(args.registry.read_text(encoding="utf-8"))
    if args.action == "check-registration":
        from .high_fidelity import registration_report
        reports = {name: registration_report(raw) for name, raw in config.get("models", {}).items()}
        print(json.dumps({"models": reports, "network_checked": False}, indent=2, ensure_ascii=False))
        return 0 if reports and all(r["status"] == "registration_complete" for r in reports.values()) else 2
    if args.evidence_dir is None:
        parser.error("--evidence-dir is required for runtime ownership and durable receipts")
    from .runtime import load_runtime
    runtime = load_runtime(config, evidence_dir=args.evidence_dir)
    try:
        if args.action == "serve":
            import uvicorn
            from dsnnml.service.coupling_nextstage_api import create_coupling_app
            uvicorn.run(create_coupling_app(runtime), host=args.host, port=args.port)
            return 0
        if args.group is None:
            parser.error("--group is required")
        if args.action == "preflight":
            report = runtime.preflight(args.group)
            code = 0 if report["ready"] else 2
        else:
            if args.initial_state is None or not args.idempotency_key:
                parser.error("solve requires --initial-state and --idempotency-key")
            state = json.loads(args.initial_state.read_text(encoding="utf-8"))
            report = runtime.solve(args.group, state, args.idempotency_key)
            code = 0 if report["status"] == "converged" else 2
        print(json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False))
        return code
    finally:
        runtime.close()


if __name__ == "__main__":
    raise SystemExit(main())
