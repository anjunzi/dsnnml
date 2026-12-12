"""Opt-in real HTTP helper completion followed by an SDK inventory failure.

One synthetic LSTM epoch and publication-only retry, using the existing isolated
MinIO. No algorithm/helper mocks. Not collected or run by ordinary pytest.
"""

import argparse
import json
import sys
from contextlib import closing
from pathlib import Path
from unittest.mock import patch


class FinalInventoryUnavailable(ConnectionError):
    """An injected external list operation failure, not a physical outage."""


def verify(*, config_root, output, prefix, expected_image, run_minimal_cpu=False):
    if not run_minimal_cpu:
        raise ValueError("explicit --run-minimal-cpu is required")
    if sys.platform != "linux" or sys.version_info[:3] != (3, 8, 20):
        raise ValueError("Linux Python 3.8.20 is required; WIN01 remains pending")
    from scripts import verify_minio_publication as command

    output = Path(output)
    real_client = command.boto3.client
    observations = {"inventory_calls": 0}
    owner_options = []  # Secrets stay in memory; never include this in evidence.

    def create_client(service, **options):
        client = real_client(service, **options)
        if service == "s3" and "aws_session_token" not in options:
            assert not owner_options, "unexpected second owner client"
            owner_options.append(dict(options))
            get_paginator = client.get_paginator

            def paginator(name):
                delegate = get_paginator(name)
                if name != "list_object_versions":
                    return delegate

                class InventoryBoundary:
                    def paginate(self, **request):
                        observations["inventory_calls"] += 1
                        # Existing LSTM helper: initial inventory, partial PUTs,
                        # completed retry inventory, then outer final inventory.
                        if observations["inventory_calls"] == 4:
                            raise FinalInventoryUnavailable("synthetic final inventory unavailable")
                        return delegate.paginate(**request)

                return InventoryBoundary()

            client.get_paginator = paginator
        return client

    with patch.object(command.boto3, "client", side_effect=create_client):
        try:
            command.verify(config_root=config_root, output=output, prefix=prefix,
                           expected_image=expected_image, run_minimal_cpu=True)
        except FinalInventoryUnavailable:
            pass
        else:
            raise AssertionError("final inventory boundary was not exercised")

    report = json.loads((output / "acceptance.json").read_text("utf-8"))
    assert observations["inventory_calls"] == 4
    assert report["status"] == "failed" and report["production_approved"] is False
    assert report["http_acceptance_phase"] == "returned"
    assert report["training_requested"] is True and report["training_executed"] is True
    assert report["training_epochs"] == 1 and report["retry_training_executed"] is False
    assert report["algorithm_http_verified"] is True
    assert report["failed_run"]["status"] == "failed"
    assert report["succeeded_run"]["status"] == "succeeded"
    assert report["checks"] and report["original_files"] and report["committed_card"]
    assert "new_objects" not in report and "old_version_identity_after_sha256" not in report

    # Separate follow-up observation must not rewrite the failed verifier report.
    original_report_bytes = (output / "acceptance.json").read_bytes()
    with closing(real_client("s3", **owner_options[0])) as owner:
        after = command.inventory(owner)
    old_rows = [row for row in after if not row[0].startswith(prefix)]
    new_rows = [row for row in after if row[0].startswith(prefix)]
    assert len(old_rows) == report["old_version_count"]
    assert command.digest_rows(old_rows) == report["old_version_identity_sha256"]
    assert len(new_rows) == 3 and all(row[2] == "Versions" for row in new_rows)
    from tests.service.minio_publication_acceptance import preserved

    assert preserved(output / "jobs" / report["root_job_id"]) == report["original_files"]
    assert (output / "acceptance.json").read_bytes() == original_report_bytes
    result = dict(status="passed", scope="final_inventory_failure_reporting_only",
                  failure_injection="external SDK paginator; not physical network loss",
                  verifier_status="failed", helper_phase="returned", inventory_calls=4,
                  training_epochs=1, retry_training_executed=False, production_approved=False,
                  old_versions_preserved=len(old_rows), new_versions=len(new_rows),
                  new_bytes=sum(row[4] for row in new_rows),
                  original_files_preserved=len(report["original_files"]),
                  root_job_id=report["root_job_id"], retry_job_id=report["retry_job_id"])
    with (output / "failure-window.json").open("x", encoding="utf-8") as stream:
        json.dump(result, stream, ensure_ascii=False, indent=2)
        stream.write("\n")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--prefix", required=True)
    parser.add_argument("--expected-image", required=True)
    parser.add_argument("--run-minimal-cpu", action="store_true")
    args = parser.parse_args()
    result = verify(config_root=args.config, output=args.output, prefix=args.prefix,
                    expected_image=args.expected_image, run_minimal_cpu=args.run_minimal_cpu)
    print(json.dumps(result, ensure_ascii=False))


if __name__ == "__main__":
    main()
