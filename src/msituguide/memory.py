"""Lecture estimates, not a substitute for measuring a real runtime."""

import math


def inference_memory_gb(
    num_params: float, bytes_per_param: float, temp_activation_gb: float = 0
) -> float:
    if any(
        not math.isfinite(value) or value < 0
        for value in (num_params, bytes_per_param, temp_activation_gb)
    ):
        raise ValueError("Memory inputs must be finite and non-negative")
    return num_params * bytes_per_param / 1e9 + temp_activation_gb


def training_memory_gb(num_params: float, bytes_per_param: float, activation_gb: float) -> float:
    """Simplified same-dtype parameters + gradients + two Adam states + activations."""
    return 4 * inference_memory_gb(num_params, bytes_per_param) + inference_memory_gb(
        0, 0, activation_gb
    )
