r"""Fused element-wise kernels for the per-position hot path of the classic engines.

On a GPU, the classic engines are launch-bound: one position update runs about
50 small element-wise operations of a few microseconds each, and launching one
from Python costs more than running it. Each function here does such a chain
in one CuPy `ElementwiseKernel` for complex CuPy arrays, and falls back to the
same NumPy expression otherwise, so CPU results are unchanged.

The kernels are compiled once per dtype on first use and cached by CuPy.
"""

from functools import cache

from PtyLab.utils.gpuUtils import getArrayModule, isGpuArray

__all__ = ["abs2", "abs_diff", "add_scaled", "amplitude_ratio", "pie_step"]


@cache
def _kernels():
    """Build the CuPy kernels on first GPU use, so importing needs no CuPy.

    Type names: `T` is the complex field type, `R` its real counterpart.
    """
    import cupy

    def kernel(params, out, body, name):
        return cupy.ElementwiseKernel(params, out, body, f"ptylab_{name}")

    abs2_body = "x.real() * x.real() + x.imag() * x.imag()"
    return {
        # |x|^2
        "abs2": kernel("T x", "R y", f"y = {abs2_body}", "abs2"),
        # P^* D / (alpha Pmax + (1 - alpha) |P|^2): PIE step before the mode sum
        "pie_step": kernel(
            "T x, R xmax, T d, R alpha",
            "T w",
            f"w = conj(x) / (alpha * xmax + (1 - alpha) * ({abs2_body})) * d",
            "pie_step",
        ),
        # a + beta s; beta has the field type so a Python float can set it
        "add_scaled": kernel(
            "T a, T s, T beta", "T out", "out = a + beta * s", "add_scaled"
        ),
        # sqrt(Im / (Ie + eps))
        "amplitude_ratio": kernel(
            "R im, R ie, R eps",
            "R out",
            "out = sqrt(im / (ie + eps))",
            "amplitude_ratio",
        ),
        # |a - b|
        "abs_diff": kernel("R a, R b", "R out", "out = abs(a - b)", "abs_diff"),
    }


def _fusable(x, *others):
    """Complex CuPy array, and every other array has the same dtype.

    Mixed precision (say a complex128 exit wave next to a complex64 probe)
    takes the NumPy-style path, which upcasts like the original code.
    """
    return (
        isGpuArray(x)
        and x.dtype.kind == "c"
        and all(o.dtype == x.dtype for o in others)
    )


def abs2(x):
    r"""Squared magnitude $|x|^2$ of a complex array.

    Args:
        x (ndarray): Complex array, NumPy or CuPy.

    Returns:
        ndarray: Real array of the same shape, in the real counterpart of `x`'s dtype.
    """
    if not _fusable(x):
        return getArrayModule(x).abs(x) ** 2
    import cupy

    return _kernels()["abs2"](x, cupy.empty(x.shape, dtype=x.real.dtype))


def pie_step(x, xmax, d, alpha):
    r"""Weighted PIE step $w = \frac{x^*}{\alpha x_{\max} + (1-\alpha)|x|^2}\,d$.

    With $x$ the probe this is the object-update direction of mPIE (and with
    $x$ the object patch the probe-update direction), before the sum over modes.

    Args:
        x (ndarray): Complex probe or object patch.
        xmax (ndarray): $\max_{x,y}\sum_{\text{modes}}|x|^2$, broadcastable to `x`.
        d (ndarray): Exit-wave correction $\Delta\psi$, broadcastable to `x`.
        alpha (float): Regularization weight $\alpha$.

    Returns:
        ndarray: Complex array of the broadcast shape.
    """
    if not _fusable(x, d):
        absx2 = getArrayModule(x).abs(x) ** 2
        return x.conj() / (alpha * xmax + (1 - alpha) * absx2) * d
    import cupy

    # a scalar xmax would leave the kernel's real type R undecided
    xmax = cupy.asarray(xmax, dtype=x.real.dtype)
    return _kernels()["pie_step"](x, xmax, d, alpha)


def add_scaled(a, s, beta):
    r"""$a + \beta s$ in one pass.

    Args:
        a (ndarray): Complex array.
        s (ndarray): Complex array, broadcastable to `a`.
        beta (float): Step size $\beta$.

    Returns:
        ndarray: Complex array of the broadcast shape.
    """
    if not _fusable(a, s):
        return a + beta * s
    return _kernels()["add_scaled"](a, s, beta)


def amplitude_ratio(Imeasured, Iestimated, eps):
    r"""Amplitude projection factor $\sqrt{I_m / (I_e + \epsilon)}$.

    Args:
        Imeasured (ndarray): Measured intensity $I_m$.
        Iestimated (ndarray): Estimated intensity $I_e$, same dtype.
        eps (float): Small $\epsilon$ that avoids a division by zero.

    Returns:
        ndarray: Real array of the broadcast shape.
    """
    if not (isGpuArray(Iestimated) and Iestimated.dtype == Imeasured.dtype):
        return getArrayModule(Iestimated).sqrt(Imeasured / (Iestimated + eps))
    return _kernels()["amplitude_ratio"](Imeasured, Iestimated, eps)


def abs_diff(a, b):
    r"""Absolute difference $|a - b|$ of two real arrays of the same dtype.

    Args:
        a (ndarray): Real array.
        b (ndarray): Real array, same dtype.

    Returns:
        ndarray: Real array of the broadcast shape.
    """
    if not (isGpuArray(a) and a.dtype == b.dtype and a.dtype.kind == "f"):
        return abs(a - b)
    return _kernels()["abs_diff"](a, b)
