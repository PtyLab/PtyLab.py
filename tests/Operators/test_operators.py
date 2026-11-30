from types import SimpleNamespace

import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_almost_equal

from PtyLab.Operators.Operators import (
    aspw,
    fresnelPropagator,
    propagate_fraunhofer,
    propagate_fresnel,
    scaledASP,
)
from PtyLab.utils.utils import circ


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


@pytest.mark.skip(reason="fresnelPropagator not yet validated")
def test_fresnelPropagator(wave_params):
    p = wave_params
    E_out = fresnelPropagator(p["E_in"], 0, p["wavelength"], p["L"])
    assert_almost_equal(p["E_in"], E_out)


@pytest.mark.parametrize("size", [31, 32], ids=["odd", "even"])
@pytest.mark.parametrize("unshifted", [False, True], ids=["centered", "unshifted"])
def test_fraunhofer_tilt_has_expected_frequency_peak(size, unshifted):
    """A tilted plane wave fixes Fourier sign, axes, centering and normalization."""
    coordinates = np.arange(size) - size // 2
    y, x = np.meshgrid(coordinates, coordinates, indexing="ij")
    field = np.exp(2j * np.pi * (3 * x - 2 * y) / size)
    expected = np.zeros((size, size), dtype=complex)
    expected[size // 2 - 2, size // 2 + 3] = size
    if unshifted:
        field = np.fft.ifftshift(field)
        expected = np.fft.ifftshift(expected)
    _, actual = propagate_fraunhofer(
        field, SimpleNamespace(fftshiftSwitch=unshifted), SimpleNamespace(esw=field)
    )
    assert_allclose(actual, expected, rtol=2e-13, atol=2e-13 * size)


@pytest.mark.parametrize("size", [511, 512], ids=["odd", "even"])
def test_fresnel_gaussian_matches_finite_distance_intensity(size):
    """A Gaussian waist must broaden analytically and remain centered.

    The waist spans 20 source pixels and the window exceeds 25 waists,
    keeping sampling and truncation errors negligible at this distance.
    Odd/even grids guard against the former endpoint-inclusive phase grid:
    it changed the spacing and also displaced the origin on even grids.
    Compare intensity because the operator omits the detector-plane phase.
    """
    wavelength, distance, pitch, waist = 532e-9, 0.02, 4e-6, 80e-6
    coordinates = (np.arange(size) - size // 2) * pitch
    x, y = np.meshgrid(coordinates, coordinates)
    field = np.exp(-(x**2 + y**2) / waist**2).astype(np.complex128)
    detector_coordinates = (
        np.fft.fftshift(np.fft.fftfreq(size, d=pitch)) * wavelength * distance
    )
    qx, qy = np.meshgrid(detector_coordinates, detector_coordinates)
    rayleigh_range = np.pi * waist**2 / wavelength
    width = waist * np.sqrt(1 + (distance / rayleigh_range)**2)
    expected = np.exp(-2 * (qx**2 + qy**2) / width**2)

    reconstruction = SimpleNamespace(
        esw=field, wavelength=wavelength, zo=distance, dxp=pitch
    )
    _, output = propagate_fresnel(
        field, SimpleNamespace(fftshiftSwitch=False), reconstruction
    )
    intensity = np.abs(output)**2
    intensity /= intensity.max()
    error = np.linalg.norm(intensity - expected) / np.linalg.norm(expected)
    assert error < 1e-10, f"Relative Gaussian intensity error={error:.6g}"
