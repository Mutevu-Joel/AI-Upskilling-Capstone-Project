from types import SimpleNamespace

import pytest

from msituguide.runtime import supports_native_bf16


def test_cpu_does_not_probe_cuda_precision():
    torch = SimpleNamespace(cuda=SimpleNamespace(is_available=lambda: False))
    assert not supports_native_bf16(torch)


@pytest.mark.parametrize("native", [False, True])
def test_modern_torch_excludes_emulation(native):
    def supported(*, including_emulation=True):
        return including_emulation or native

    torch = SimpleNamespace(
        cuda=SimpleNamespace(is_available=lambda: True, is_bf16_supported=supported)
    )
    assert supports_native_bf16(torch) is native


@pytest.mark.parametrize(("major", "expected"), [(7, False), (8, True)])
def test_legacy_torch_checks_hardware_capability(major, expected):
    torch = SimpleNamespace(
        cuda=SimpleNamespace(
            is_available=lambda: True,
            is_bf16_supported=lambda: True,
            get_device_capability=lambda: (major, 0),
        )
    )
    assert supports_native_bf16(torch) is expected
