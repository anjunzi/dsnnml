"""Explicit maintainer preparation/check of approved S3 copies; never trains."""

import argparse
import json
import os
import sys

from dsnnml.service.s3_service_config import S3ConfigurationError, load_s3_config


def environment_credentials():
    """Only the service-specific explicit environment, no SDK fallback chain."""
    return {"access_key": os.environ.get("DSNNML_S3_ACCESS_KEY", ""),
            "secret_key": os.environ.get("DSNNML_S3_SECRET_KEY", ""),
            "session_token": os.environ.get("DSNNML_S3_SESSION_TOKEN")}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("prepare", "check"))
    parser.add_argument("--config", required=True)
    parser.add_argument("--config-sha256", required=True, help="Independent approved SHA-256 of exact config bytes")
    args = parser.parse_args()
    try:
        config = load_s3_config(args.config, sha256=args.config_sha256)
        with config.open_inputs(prepare=args.mode == "prepare", **environment_credentials()):
            print(json.dumps({"status": "passed", "mode": args.mode, "config_sha256": config.sha256,
                              "approved_sources": len(config.sources), "download_allowed": args.mode == "prepare",
                              "training_performed": False, "production_approved": False}))
    except S3ConfigurationError:
        print("S3_INPUT_CONFIG_REJECTED: check approved config, credentials, source and prepared copy; no fallback.",
              file=sys.stderr)
        raise SystemExit(2) from None


if __name__ == "__main__":
    main()
