"""Smoke test for baidu/Unlimited-OCR-2 on a single image."""

import argparse
import sys
import time
from pathlib import Path

import torch
from transformers import AutoModel, AutoTokenizer

DEFAULT_MODEL_NAME = "baidu/Unlimited-OCR-2"
DEFAULT_OUTPUT_PATH = "output/smoke"


def parse_args() -> argparse.Namespace:
    """Parse CLI arguments."""
    parser = argparse.ArgumentParser(
        description="Run Unlimited-OCR-2 smoke test on an image file."
    )
    parser.add_argument(
        "image_file",
        help="Path to the input image file (e.g., PNG or JPG).",
    )
    parser.add_argument(
        "--model",
        default=DEFAULT_MODEL_NAME,
        help=f"Hugging Face model ID (default: {DEFAULT_MODEL_NAME}).",
    )
    parser.add_argument(
        "--output-path",
        default=DEFAULT_OUTPUT_PATH,
        help=f"Directory to save OCR outputs (default: {DEFAULT_OUTPUT_PATH}).",
    )
    return parser.parse_args()


def main() -> int:
    """Load Unlimited-OCR-2, run inference, and print timing and memory stats."""
    args = parse_args()
    image_path = Path(args.image_file)
    if not image_path.is_file():
        print(f"Error: Image file not found: {image_path}", file=sys.stderr)
        return 1

    if not torch.cuda.is_available():
        print("Error: CUDA GPU is required for Unlimited-OCR-2 bfloat16 inference.", file=sys.stderr)
        return 1

    output_dir = Path(args.output_path)
    output_dir.mkdir(parents=True, exist_ok=True)

    name = args.model
    try:
        torch.cuda.reset_peak_memory_stats()
        load_start = time.perf_counter()
        tokenizer = AutoTokenizer.from_pretrained(name, trust_remote_code=True)
        model = (
            AutoModel.from_pretrained(
                name,
                trust_remote_code=True,
                use_safetensors=True,
                torch_dtype=torch.bfloat16,
            )
            .eval()
            .cuda()
        )
        torch.cuda.synchronize()
        load_time = time.perf_counter() - load_start

        infer_start = time.perf_counter()
        result = model.infer(
            tokenizer,
            image_file=str(image_path),
            output_path=str(output_dir),
            save_results=True,
        )
        torch.cuda.synchronize()
        infer_time = time.perf_counter() - infer_start
        peak_mem_mb = torch.cuda.max_memory_allocated() / (1024 ** 2)
    except Exception as exc:
        print(f"Error during OCR smoke test: {exc}", file=sys.stderr)
        return 1

    print("=== Unlimited-OCR-2 Smoke Test ===")
    print(f"Model         : {name}")
    print(f"Image         : {image_path}")
    print(f"Output path   : {output_dir}")
    print(f"Load time     : {load_time:.2f} s")
    print(f"Inference time: {infer_time:.2f} s")
    print(f"Peak GPU mem  : {peak_mem_mb:.1f} MB ({peak_mem_mb / 1024:.2f} GB)")
    print("--- Raw OCR Text ---")
    print(result if result is not None else "[No return value; check output directory]")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
