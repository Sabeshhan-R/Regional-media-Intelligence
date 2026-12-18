"""Verify Python, PyTorch, CUDA availability, GPU name, and VRAM."""

import platform
import sys


def main() -> int:
    """Print environment and GPU diagnostics."""
    print(f"Python version : {sys.version.split()[0]} ({platform.architecture()[0]})")

    try:
        import torch
    except ImportError as exc:
        print(f"PyTorch        : NOT INSTALLED ({exc})")
        return 1

    print(f"PyTorch version: {torch.__version__}")
    cuda_available = torch.cuda.is_available()
    print(f"CUDA available : {cuda_available}")
    print(f"CUDA runtime   : {torch.version.cuda or 'None'}")

    if not cuda_available:
        print("GPU            : None detected")
        return 0

    device_count = torch.cuda.device_count()
    for idx in range(device_count):
        props = torch.cuda.get_device_properties(idx)
        vram_gb = props.total_memory / (1024 ** 3)
        print(f"GPU [{idx}]        : {props.name}")
        print(f"VRAM [{idx}]       : {vram_gb:.2f} GB ({props.total_memory // (1024 ** 2)} MB)")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
