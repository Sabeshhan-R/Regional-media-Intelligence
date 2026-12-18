"""Evaluate brand-directed sentiment accuracy and confusion matrix on tests/sentiment_eval.json."""

import argparse
import json
import sys
from pathlib import Path

from pipeline.analyze import analyze_article

LABELS = ("positive", "neutral", "negative")
DEFAULT_EVAL_PATH = Path("tests/sentiment_eval.json")


def main() -> int:
    parser = argparse.ArgumentParser(description="Run sentiment evaluation on hand-labelled articles.")
    parser.add_argument("--dataset", default=str(DEFAULT_EVAL_PATH), help="Path to sentiment_eval.json")
    args = parser.parse_args()

    dataset_path = Path(args.dataset)
    if not dataset_path.is_file():
        print(f"Evaluation dataset not found: {dataset_path}", file=sys.stderr)
        return 1

    items = json.loads(dataset_path.read_text(encoding="utf-8"))
    matrix: dict[str, dict[str, int]] = {exp: {pred: 0 for pred in LABELS} for exp in LABELS}
    correct = 0
    failed = 0
    mismatches: list[dict[str, str]] = []

    for item in items:
        expected = item["expected_sentiment"]
        try:
            res = analyze_article(
                text=item["text"],
                brand=item["brand"],
                aliases=tuple(item.get("aliases", [item["brand"]])),
                language=item.get("language", "hi"),
            )
            if res is None:
                failed += 1
                print(f"[{item['id']}] FAILED (returned None)")
                continue
            predicted = res.sentiment
            matrix[expected][predicted] += 1
            if predicted == expected:
                correct += 1
            else:
                mismatches.append(
                    {
                        "id": item["id"],
                        "expected": expected,
                        "predicted": predicted,
                        "reason": res.sentiment_reason,
                        "quote": res.evidence_quote,
                    }
                )
            print(
                f"[{item['id']:<18}] brand={item['brand']:<10} expected={expected:<8} "
                f"predicted={predicted:<8} score={res.sentiment_score:+.2f}"
            )
        except Exception as exc:
            failed += 1
            print(f"[{item['id']}] ERROR: {exc}", file=sys.stderr)

    evaluated = len(items) - failed
    accuracy = (correct / evaluated * 100.0) if evaluated else 0.0

    print("\n" + "=" * 64)
    print(f"Evaluated: {evaluated}/{len(items)} | Correct: {correct} | Accuracy: {accuracy:.1f}%")
    print("=" * 64)
    print("Confusion Matrix (rows = expected, cols = predicted):")
    header = f"{'':<12} | " + " | ".join(f"{lbl:>8}" for lbl in LABELS)
    print(header)
    print("-" * len(header))
    for exp in LABELS:
        row_vals = " | ".join(f"{matrix[exp][pred]:>8}" for pred in LABELS)
        print(f"{exp:<12} | {row_vals}")

    if mismatches:
        print("\nMisclassified items:")
        for m in mismatches:
            print(
                f"  - {m['id']}: expected={m['expected']}, predicted={m['predicted']} | "
                f"reason={m['reason']} | quote={m['quote']}"
            )
    return 0 if failed == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
