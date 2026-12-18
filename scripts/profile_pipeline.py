"""Profile pipeline stage timings (cold vs cached) on a document ID."""

import argparse
import sys

from pipeline.orchestrator import process_document


def main() -> int:
    parser = argparse.ArgumentParser(description="Profile pipeline stage timings for a document.")
    parser.add_argument("--document-id", type=int, required=True, help="Document ID to profile.")
    parser.add_argument("--runs", type=int, default=2, help="Number of runs (e.g. 2 to compare cold vs cached).")
    args = parser.parse_args()

    for run_idx in range(1, args.runs + 1):
        try:
            summary = process_document(args.document_id)
            label = "Run 1 (cold/initial)" if run_idx == 1 else f"Run {run_idx} (cached)"
            print(f"=== {label} ===")
            for stage, sec in summary.get("timings", {}).items():
                print(f"  {stage:<22}: {sec:.3f} s")
        except Exception as exc:
            print(f"Profile run {run_idx} failed: {exc}", file=sys.stderr)
            return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
