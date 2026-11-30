"""Hardware-aware precision selection, compatible with older PyTorch releases."""

from __future__ import annotations

from typing import Any


def supports_native_bf16(torch: Any) -> bool:
    """Do not select emulated bfloat16 on T4/V100-class CUDA devices."""
    if not torch.cuda.is_available():
        return False
    try:
        return bool(torch.cuda.is_bf16_supported(including_emulation=False))
    except TypeError:
        # Older supported Torch versions do not expose including_emulation.
        return bool(
            torch.cuda.get_device_capability()[0] >= 8 and torch.cuda.is_bf16_supported()
        )
