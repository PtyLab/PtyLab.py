r"""Propagation kernels for ``PtyLab.Operators.Operators``.

Two layers:

- Plain builders (`quad_phase`, `asp_transfer_function`, `scaled_asp_factors`)
  return one 2-D NumPy kernel on the centred `fft2c` grid (zero at index
  ``N // 2``). The standalone functions `aspw`, `scaledASP`, ... and the
  GradientEngine use them.
- Cached kernels for the propagators (`fresnel_kernel`, `asp_kernel`,
  `scaled_asp_kernels`, `two_step_kernels`) are complex64 on the field's
  device: ``(N, N)`` for one wavelength, else ``(nlambda, 1, 1, 1, N, N)``.
  Both broadcast over the object modes, probe modes and slices of a
  ``(nlambda, nosm, npsm, nslice, N, N)`` field, so modes need no copies.
  Frequency-domain kernels are stored in plain `fft2` order (zero frequency
  first): a convolution commutes with circular shifts, so
  ``ifft2c(K * fft2c(u)) == ifft2(ifftshift(K) * fft2(u))`` exactly, for any
  ``N``, and the propagators skip the two shift copies of each transform.

Why a cache: the engines propagate once per scan position. Rebuilding a kernel
costs 20-40 % of an FFT pair on CPU, and on GPU a host-to-device copy per
position would cost more than the FFTs. Cache hits return the stored array:
treat it as read-only. The key holds ``on_gpu`` but not the GPU id, so call
`clear_cache` after switching GPUs.
"""

from functools import lru_cache

import numpy as np

# Kernels kept per builder. zPIE changes the distance every iteration, so a few
# entries are enough; each is one (nlambda, N, N) complex64 stack.
cache_size = 30


def centred_grid(N, d):
    r"""1-D coordinates $(n - N/\!/2)\,d$: spacing `d`, zero at index ``N // 2`` like `fft2c`."""
    return (np.arange(int(N)) - int(N) // 2) * d


def quad_phase(z, wavelength, N, dx):
    r"""Quadratic Fresnel phase $Q = \exp[i\pi (x^2 + y^2) / (\lambda z)]$, shape ``(N, N)``.

    Args:
        z (float): Nonzero propagation distance in meters. Reversing its sign conjugates $Q$.
        wavelength (float): Wavelength in meters.
        N (int): Grid size.
        dx (float): Pixel size in meters; $x$ is `centred_grid(N, dx)`.

    Returns:
        ndarray: Complex128 NumPy array of unit magnitude.
    """
    x = centred_grid(N, dx)
    X, Y = np.meshgrid(x, x)
    return np.exp(1.0j * np.pi / (wavelength * z) * (X**2 + Y**2))


def asp_transfer_function(z, wavelength, N, L, bandlimit=True):
    r"""Band-limited angular-spectrum transfer function, centred order, shape ``(N, N)``.

    $$
    H(f_x, f_y) = W \exp\left[i k |z| \sqrt{1 - \lambda^2 (f_x^2 + f_y^2)}\right],
    \qquad f = (n - N/\!/2) / L,
    $$

    conjugated for $z < 0$. $W$ is the circular band limit
    $|f| < L / (\lambda \sqrt{L^2 + 4 z^2})$ of Matsushima & Shimobaba (2009),
    which keeps the kernel's phase sampled finely enough. With `bandlimit`,
    evanescent frequencies ($\lambda |f| \ge 1$) are also removed.

    Args:
        z (float): Propagation distance in meters.
        wavelength (float): Wavelength in meters.
        N (int): Grid size.
        L (float): Field of view $N\,dx$ in meters.
        bandlimit (bool, optional): Remove evanescent frequencies. Defaults to True.

    Returns:
        ndarray: Complex128 NumPy array.
    """
    a_z = abs(z)
    k = 2 * np.pi / wavelength
    f = centred_grid(N, 1 / L)
    Fx, Fy = np.meshgrid(f, f)
    # Matsushima band limit, as a circle of radius f_max
    f_max = L / (wavelength * np.sqrt(L**2 + 4 * a_z**2))
    W = Fx**2 + Fy**2 < f_max**2
    # 1 - (lambda f)^2 < 0 is evanescent: clip so the root exists, mask it out
    exponent = 1 - (Fx * wavelength) ** 2 - (Fy * wavelength) ** 2
    mask = exponent > 0 if bandlimit else 1
    phase = k * a_z * np.sqrt(np.clip(exponent, 0, np.inf))
    H = mask * (np.cos(phase) + 1j * np.sin(phase))
    if z < 0:
        H = H.conj()
    return H * W


def scaled_asp_factors(z, wavelength, N, dx, dq, bandlimit=True):
    r"""Chirps $Q_1$ (source plane) and $Q_2$ (frequency plane) of the scaled angular spectrum.

    With $m = dq / dx$ and $k = 2\pi/\lambda$:

    $$
    Q_1 = \exp\left[\frac{ik(1 - m)}{2z} r_1^2\right], \qquad
    Q_2 = \exp\left[-\frac{2 i \pi^2 z}{m k} f^2\right],
    $$

    so that $u_2 = Q_3\,\mathcal{F}^{-1}[Q_2\,\mathcal{F}(Q_1 u_1)]$ samples the
    field at pixel size $dq$ (Schmidt, *Numerical Simulation of Optical Wave
    Propagation*, 2010). With `bandlimit`, both chirps are cut where their
    phase changes by more than $\pi$ per sample.

    Args:
        z (float): Propagation distance in meters.
        wavelength (float): Wavelength in meters.
        N (int): Grid size.
        dx (float): Source pixel size in meters.
        dq (float): Target pixel size in meters.
        bandlimit (bool, optional): Cut undersampled chirp regions. Defaults to True.

    Returns:
        tuple: ``(Q1, Q2)``, complex128 NumPy arrays of shape ``(N, N)``.
    """
    k = 2 * np.pi / wavelength
    m = dq / dx
    x1 = centred_grid(N, dx)
    X1, Y1 = np.meshgrid(x1, x1)
    f = centred_grid(N, 1 / (N * dx))
    FX, FY = np.meshgrid(f, f)

    Q1 = np.exp(1.0j * k / 2 * (1 - m) / z * (X1**2 + Y1**2))
    Q2 = np.exp(-1.0j * np.pi**2 * 2 * z / m / k * (FX**2 + FY**2))
    if bandlimit:
        # Q1 is sampled while |dphi/dx| dx <= pi: r1 <= lambda z / (2 dx |1 - m|)
        if m != 1:
            r1_max = wavelength * z / (2 * dx * (1 - m))
            Q1 = Q1 * (X1**2 + Y1**2 < r1_max**2)
        # Q2 likewise in frequency: f <= m N dx / (2 lambda z)
        f_max = m / (2 * z * wavelength * (1 / (N * dx)))
        Q2 = Q2 * (FX**2 + FY**2 < f_max**2)
    return Q1, Q2


def _on_device(array, on_gpu):
    """NumPy array, or its CuPy copy when the field lives on the GPU."""
    if not on_gpu:
        return array
    import cupy  # only reached for GPU fields, so CuPy is installed

    return cupy.asarray(array)


def _stack(kernels, on_gpu, unshifted=False):
    """Per-wavelength ``(N, N)`` kernels -> one complex64 array on the field's device.

    One kernel stays ``(N, N)`` and broadcasts against a field of any rank;
    several become ``(nlambda, 1, 1, 1, N, N)``, one per wavelength axis entry.
    `unshifted` puts frequency-domain kernels in plain `fft2` order (zero frequency first).
    """
    stacked = np.stack(kernels).astype(np.complex64)
    if unshifted:
        stacked = np.fft.ifftshift(stacked, axes=(-2, -1))
    stacked = stacked[0] if len(kernels) == 1 else stacked[:, None, None, None]
    return _on_device(stacked, on_gpu)


@lru_cache(cache_size)
def fresnel_kernel(z, wavelength, N, dx, on_gpu):
    """`quad_phase` as a cached complex64 kernel."""
    return _stack([quad_phase(z, wavelength, N, dx)], on_gpu)


@lru_cache(cache_size)
def asp_kernel(z, wavelengths, N, L, on_gpu):
    """`asp_transfer_function` per wavelength, in plain `fft2` order.

    `wavelengths` is a tuple, so the cache can hash it.
    """
    kernels = [asp_transfer_function(z, wl, N, L) for wl in wavelengths]
    return _stack(kernels, on_gpu, unshifted=True)


@lru_cache(cache_size)
def scaled_asp_kernels(z, wavelengths, N, dx, dq, on_gpu):
    """`scaled_asp_factors` per wavelength: ``(Q1, Q2)``, Q2 in plain `fft2` order."""
    Q1, Q2 = zip(*[scaled_asp_factors(z, wl, N, dx, dq) for wl in wavelengths])
    return _stack(Q1, on_gpu), _stack(Q2, on_gpu, unshifted=True)


@lru_cache(cache_size)
def two_step_kernels(z, wavelengths, N, L, dx, on_gpu):
    r"""Kernels of the two-step polychrome propagator: ``(H, Q)``.

    Fresnel at $\lambda$ over $\tilde z = z \lambda_0 / \lambda$ uses
    $Q_{\lambda, \tilde z} = Q_{\lambda_0, z}$, so it lands on the
    $\lambda_0$ detector grid. $H_\lambda$ first covers the rest,
    $z - \tilde z = z(1 - \lambda_0/\lambda)$, by angular spectrum.
    $\lambda_0$ is ``wavelengths[0]``. `H` is in plain `fft2` order,
    `Q` (real space) in centred order.
    """
    wl0 = wavelengths[0]
    H = _stack(
        [asp_transfer_function(z * (1 - wl0 / wl), wl, N, L) for wl in wavelengths],
        on_gpu,
        unshifted=True,
    )
    return H, fresnel_kernel(z, wl0, N, dx, on_gpu)


@lru_cache(cache_size)
def asp_transfer_function_cached(z, wavelength, N, L, on_gpu, bandlimit=True):
    """`asp_transfer_function` on the requested device, complex128, for `aspw`."""
    return _on_device(asp_transfer_function(z, wavelength, N, L, bandlimit), on_gpu)


CACHED_KERNELS = (
    fresnel_kernel,
    asp_kernel,
    scaled_asp_kernels,
    two_step_kernels,
    asp_transfer_function_cached,
)
