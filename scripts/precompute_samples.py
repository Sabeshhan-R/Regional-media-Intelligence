"""Build and optionally restore precomputed demo samples into samples/precomputed/."""

import argparse
import sys

from pipeline.demo_data import build_precomputed_samples, restore_precomputed_demo


def main() -> int:
    parser = argparse.ArgumentParser(description="Precompute offline demo samples.")
    parser.add_argument("--restore", action="store_true", help="Also restore into active SQLite DB.")
    args = parser.parse_args()

    try:
        snap = build_precomputed_samples()
        print(f"Precomputed snapshot saved to: {snap}")
        if args.restore:
            counts = restore_precomputed_demo(snap)
            print(f"Restored into active DB: {counts}")
        return 0
    except Exception as exc:
        print(f"Failed to precompute samples: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
