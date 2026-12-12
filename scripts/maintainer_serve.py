"""PID-1 service entry for a maintainer-enrolled, same-host planned-stop store."""
import argparse

from dsnnml.service.maintainer_session import MaintainerSession


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pin", required=True, help="Independent public-key SHA-256 from maintainer init")
    parser.add_argument("--jobs", default="/jobs")
    parser.add_argument("--public", default="/maintainer")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--execution-mode", choices=["thread", "process"], default="thread")
    args = parser.parse_args()
    session = MaintainerSession(args.jobs, args.public, args.pin)
    try:
        import uvicorn

        from dsnnml.service.app import create_app
        app = create_app(jobs_dir=args.jobs, execution_mode=args.execution_mode, maintainer_session=session)
        uvicorn.run(app, host="0.0.0.0", port=args.port)
    finally:
        session.close()


if __name__ == "__main__":
    main()
