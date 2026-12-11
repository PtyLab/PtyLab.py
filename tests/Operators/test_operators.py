import pytest
import numpy as np
from numpy.testing import assert_almost_equal
import unittest
from PtyLab.Operators.Operators import aspw, scaledASP, fresnelPropagator
from PtyLab.Operators._propagation_kernels import quad_phase
from PtyLab.utils.utils import circ, fft2c


@pytest.fixture
def wave_params():
    dx = 5e-6
    N = 100
    x = np.arange(-N / 2, N / 2) * dx
    X, Y = np.meshgrid(x, x)
    return {
        "dx": dx,
        "E_in": circ(X, Y, N / 2 * dx).astype(float),
        "wavelength": 600e-9,
        "z": 1e-4,
        "L": dx * N,
    }


def test_aspw(wave_params):
    p = wave_params
    E_1, _ = aspw(p["E_in"], 0, p["wavelength"], p["L"], is_FT=False)
    E_2, _ = aspw(E_1, p["z"], p["wavelength"], p["L"], is_FT=False)
    E_3, _ = aspw(E_2, -p["z"], p["wavelength"], p["L"], is_FT=False)
    assert_almost_equal(p["E_in"], E_1)
    assert_almost_equal(abs(E_1), abs(E_3))


def test_scaledASP(wave_params):
    p = wave_params
    E_1, _, _ = scaledASP(p["E_in"], p["z"], p["wavelength"], p["dx"], p["dx"])
    E_2, _, _ = scaledASP(E_1, -p["z"], p["wavelength"], p["dx"], p["dx"])
    assert_almost_equal(abs(E_2), abs(p["E_in"]))


# Analytic reference: a paraxial Gaussian beam is an exact solution of the
# Fresnel integral, so every propagator must reproduce it on its output grid.
GAUSS_WAVELENGTH = 633e-9
GAUSS_DX = 3.4e-6
GAUSS_W0 = 40e-6


def _centred_grid(N, d):
    """Coordinates with 0 at index N // 2, the centre of fft2c / ifft2c."""
    x = (np.arange(N) - N // 2) * d
    return np.meshgrid(x, x)


def _gaussian_beam(z, X, Y):
    """u(r, z) = q0/(q0 - i z) exp[-r^2 / (w0^2 (1 + i z / zR))], no exp(ikz) carrier."""
    zR = np.pi * GAUSS_W0**2 / GAUSS_WAVELENGTH  # Rayleigh range
    return zR / (zR - 1j * z) * np.exp(-(X**2 + Y**2) / GAUSS_W0**2 / (1 + 1j * z / zR))


def _misfit(a, b):
    """||c a - b|| / ||b|| with the best complex scalar c (overall scale and phase are free)."""
    c = np.vdot(a, b) / np.vdot(a, a)
    return np.linalg.norm(c * a - b) / np.linalg.norm(b)


# Odd N catches grids whose zero is not at index N // 2.
@pytest.mark.parametrize("N", [128, 127])
def test_aspw_matches_gaussian_beam(N):
    z = 2e-3
    X, Y = _centred_grid(N, GAUSS_DX)
    u, _ = aspw(_gaussian_beam(0, X, Y), z, GAUSS_WAVELENGTH, N * GAUSS_DX)
    assert _misfit(u, _gaussian_beam(z, X, Y)) < 1e-5


@pytest.mark.parametrize("N", [128, 127])
@pytest.mark.parametrize("m", [0.8, 1.0, 1.5])
def test_scaledASP_matches_gaussian_beam(N, m):
    """Output sampled at dq = m dx; exactSolution adds the output-plane phase Q3."""
    z = 2e-3
    X, Y = _centred_grid(N, GAUSS_DX)
    u, *_ = scaledASP(
        _gaussian_beam(0, X, Y),
        z,
        GAUSS_WAVELENGTH,
        GAUSS_DX,
        m * GAUSS_DX,
        exactSolution=True,
    )
    X2, Y2 = _centred_grid(N, m * GAUSS_DX)
    assert _misfit(u, _gaussian_beam(z, X2, Y2)) < 1e-6


@pytest.mark.parametrize("N", [128, 127])
def test_fresnel_matches_gaussian_beam(N):
    """Single-FFT Fresnel: u(q) = A Q2(q) F[u Q1](q), dq = lambda z / (N dx).

    Checks fresnelPropagator (full field) and the quadratic phase used by the
    "fresnel" and "twoStepPolychrome" propagators, which drop Q2.
    """
    z = 0.05
    X, Y = _centred_grid(N, GAUSS_DX)
    u0 = _gaussian_beam(0, X, Y)
    u, dq, _, Q2 = fresnelPropagator(u0, z, GAUSS_WAVELENGTH, N * GAUSS_DX)
    Xq, Yq = _centred_grid(N, dq)
    expected = _gaussian_beam(z, Xq, Yq)
    assert _misfit(u, expected) < 1e-6

    Q = quad_phase(z, GAUSS_WAVELENGTH, N, GAUSS_DX)
    assert _misfit(fft2c(u0 * Q), expected / Q2) < 1e-6
