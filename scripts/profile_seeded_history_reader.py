"""Read-only historical-adapter scaling probe, not a numerical recovery proof."""

import argparse
import json
import time
from pathlib import Path


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--database", required=True)
    parser.add_argument("--run-id", action="append", required=True)
    parser.add_argument("--layers", type=int, default=3)
    parser.add_argument("--max-base-reads", type=int)
    args = parser.parse_args(argv)
    if not 1 <= args.layers <= 8 or len(set(args.run_id)) != len(args.run_id):
        parser.error("require 1..8 layers and distinct Run ids")
    if args.max_base_reads is not None and args.max_base_reads < 0:
        parser.error("max-base-reads must be nonnegative")
    database = Path(args.database).absolute()
    if not database.is_file():
        parser.error("an existing service-owned synthetic database is required")

    from dsnnml.service.order_repository import ReadOnlyRunRepository
    from dsnnml.service.tpe_seed_completion import _FrozenCompletionReader

    class CountingReader(ReadOnlyRunRepository):
        calls = 0

        def get_run_with_order(self, run_id):
            self.calls += 1
            return super().get_run_with_order(run_id)

    repository = CountingReader(database)
    records = [repository.get_run_with_order(run_id) for run_id in args.run_id]
    if any(record is None for record in records):
        raise ValueError("diagnostic Run does not exist")
    reader = repository
    for _ in range(args.layers):
        reader = _FrozenCompletionReader(reader, records, records, None)
    repository.calls = 0
    start = time.monotonic()
    result = reader.get_run_with_order(args.run_id[0])
    elapsed, calls = time.monotonic() - start, repository.calls
    assert result == records[0]
    assert [repository.get_run_with_order(run_id) for run_id in args.run_id] == records
    print(json.dumps(dict(layers=args.layers, width=len(records), base_reads=calls,
                          elapsed_seconds=elapsed, records_unchanged=True,
                          scope="read-only adapter probe, not recovery acceptance")))
    return 2 if args.max_base_reads is not None and calls > args.max_base_reads else 0


if __name__ == "__main__":
    raise SystemExit(main())
