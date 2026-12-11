"""Fused GPU kernels in PtyLab.utils.gpuKernels must match their NumPy fallbacks.

The CPU path is the original NumPy expression, so CPU results stay bit-identical;
the GPU path is one CuPy kernel and may differ only by float32 rounding.
"""

from collections.abc import Callable
from typing import Any

import numpy as np
import pytest

from PtyLab.utils import gpuKernels
from PtyLab.utils.gpuUtils import CP_AVAILABLE, cp

HAS_GPU = CP_AVAILABLE and cp.cuda.is_available()
needs_gpu = pytest.mark.skipif(not HAS_GPU, reason="no CUDA GPU available")

N = 32
rng = np.random.default_rng(0)


def _complex(*shape, dtype=np.complex64):
    return (rng.standard_normal(shape) + 1j * rng.standard_normal(shape)).astype(dtype)


def _real(*shape):
    return rng.random(shape).astype(np.float32)


# (nlambda, nosm, npsm, nslice, N, N): probe with 3 modes, object patch with 1
P = _complex(1, 1, 3, 1, N, N)
O = _complex(1, 1, 1, 1, N, N)
D = _complex(1, 1, 3, 1, N, N)
Pmax = np.max(np.sum(np.abs(P) ** 2, axis=(0, 1, 2, 3)), axis=(-1, -2))
Im, Ie = _real(N, N), _real(N, N)

CASES: dict[str, tuple[Callable[..., Any], tuple]] = {
    "abs2": (gpuKernels.abs2, (P,)),
    "pie_step": (gpuKernels.pie_step, (P, Pmax, D, 0.1)),
    "add_scaled": (gpuKernels.add_scaled, (O, D, 0.25)),
    "amplitude_ratio": (gpuKernels.amplitude_ratio, (Im, Ie, 1e-10)),
    "abs_diff": (gpuKernels.abs_diff, (Im, Ie)),
}


def test_cpu_path_is_the_plain_numpy_expression():
    """On NumPy arrays every function is the expression the engines used before."""
    absP2 = np.abs(P) ** 2
    np.testing.assert_array_equal(gpuKernels.abs2(P), absP2)
    np.testing.assert_array_equal(
        gpuKernels.pie_step(P, Pmax, D, 0.1),
        P.conj() / (0.1 * Pmax + 0.9 * absP2) * D,
    )
    np.testing.assert_array_equal(gpuKernels.add_scaled(O, D, 0.25), O + 0.25 * D)
    np.testing.assert_array_equal(
        gpuKernels.amplitude_ratio(Im, Ie, 1e-10), np.sqrt(Im / (Ie + 1e-10))
    )
    np.testing.assert_array_equal(gpuKernels.abs_diff(Im, Ie), abs(Im - Ie))


@needs_gpu
@pytest.mark.parametrize("name", list(CASES))
def test_gpu_kernel_matches_numpy(name):
    func, args = CASES[name]
    expected = func(*args)
    gpu_args = [cp.asarray(a) if isinstance(a, np.ndarray) else a for a in args]
    result = func(*gpu_args)
    assert isinstance(result, cp.ndarray)
    # a fused kernel must not change the precision
    assert result.dtype == expected.dtype
    np.testing.assert_allclose(cp.asnumpy(result), expected, rtol=1e-5, atol=1e-6)


@needs_gpu
def test_mixed_precision_falls_back_and_upcasts():
    """complex64 probe with a complex128 correction: same upcast as plain CuPy."""
    D128 = cp.asarray(D.astype(np.complex128))
    result = gpuKernels.pie_step(cp.asarray(P), cp.asarray(Pmax), D128, 0.1)
    assert result.dtype == np.complex128
    np.testing.assert_allclose(
        cp.asnumpy(result),
        gpuKernels.pie_step(P, Pmax, D.astype(np.complex128), 0.1),
        rtol=1e-5,
    )
