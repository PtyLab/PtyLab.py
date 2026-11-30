from types import SimpleNamespace

import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_almost_equal

from PtyLab.Operators.Operators import (
    aspw,
    fresnelPropagator,
    propagate_ASP,
    propagate_fraunhofer,
    propagate_fresnel,
    propagate_scaledASP,
    propagate_scaledASP_inv,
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


@pytest.mark.parametrize("size", [63, 64], ids=["odd", "even"])
def test_asp_plane_wave_has_expected_propagation_phase(size):
    """An in-band plane wave retains amplitude and acquires its analytical phase."""
    wavelength, distance, pitch = 532e-9, 1e-3, 4e-6
    coordinates = np.arange(size) - size // 2
    y, x = np.meshgrid(coordinates, coordinates, indexing="ij")
    field = np.exp(2j * np.pi * (3 * x - 2 * y) / size)
    length = size * pitch
    phase = 2 * np.pi * distance / wavelength * np.sqrt(
        1 - (wavelength * 3 / length)**2 - (wavelength * -2 / length)**2
    )
    reconstruction = SimpleNamespace(
        esw=field, nlambda=1, nosm=1, npsm=1, Np=size,
        zo=distance, wavelength=wavelength, Lp=length,
    )
    # Both FFT paths and the conjugated backward kernel must give the same physics.
    for fftflag in (False, True):
        for inverse in (False, True):
            _, actual = propagate_ASP(
                field, SimpleNamespace(fftshiftSwitch=False), reconstruction,
                inverse=inverse, fftflag=fftflag,
            )
            expected = field * np.exp((-1j if inverse else 1j) * phase)
            # The cached transfer function is complex64.
            assert_allclose(actual.squeeze(), expected, rtol=2e-6, atol=0)


def test_asp_gaussian_matches_paraxial_intensity():
    """A well-contained paraxial Gaussian broadens with the analytical profile.

    At 2 cm the propagated 1/e^2 intensity radius is about 94 um, well
    inside the 512 um half-window. The 40 um input waist spans 10 pixels,
    and the sampling cutoff removes negligible beam content. ASP retains
    the input pixel spacing. No padding or fitted normalization is used.
    """
    size, pitch, wavelength, distance, waist = 256, 4e-6, 532e-9, 0.02, 40e-6
    coordinates = (np.arange(size) - size // 2) * pitch
    x, y = np.meshgrid(coordinates, coordinates)
    radius_squared = x**2 + y**2
    field = np.exp(-radius_squared / waist**2).astype(complex)
    rayleigh_range = np.pi * waist**2 / wavelength
    width = waist * np.sqrt(1 + (distance / rayleigh_range)**2)
    expected = (waist / width)**2 * np.exp(-2 * radius_squared / width**2)
    reconstruction = SimpleNamespace(
        esw=field, nlambda=1, nosm=1, npsm=1, Np=size,
        zo=distance, wavelength=wavelength, Lp=size * pitch,
    )
    _, output = propagate_ASP(
        field, SimpleNamespace(fftshiftSwitch=False), reconstruction
    )
    intensity = np.abs(output.squeeze())**2
    error = np.linalg.norm(intensity - expected) / np.linalg.norm(expected)
    # The reference is paraxial, whereas ASP uses the exact longitudinal
    # wavevector; allow that small physical difference and complex64 rounding.
    assert error < 1e-4, f"Relative Gaussian intensity error={error:.6g}"


@pytest.mark.parametrize("size", [255, 256], ids=["odd", "even"])
@pytest.mark.parametrize("scale", [0.75, 1.5], ids=["smaller-pixels", "larger-pixels"])
def test_scaled_asp_gaussian_matches_paraxial_field(size, scale):
    """Scaled Gaussian phase and amplitude use the centered input/output grids."""
    pitch, wavelength, distance, waist = 4e-6, 532e-9, 0.02, 40e-6
    coordinates = np.arange(size) - size // 2
    x, y = np.meshgrid(coordinates * pitch, coordinates * pitch)
    field = np.exp(-(x**2 + y**2) / waist**2).astype(complex)
    rayleigh_range = np.pi * waist**2 / wavelength
    width = waist * np.sqrt(1 + (distance / rayleigh_range)**2)
    curvature = distance * (1 + (rayleigh_range / distance)**2)
    output_radius_squared = scale**2 * (x**2 + y**2)
    # Unitary discrete normalization contributes scale relative to physical
    # field amplitude; the global exp(ikz) factor is omitted by this operator.
    expected = scale * waist / width * np.exp(
        -output_radius_squared / width**2
        + 1j * np.pi * output_radius_squared / (wavelength * curvature)
        - 1j * np.arctan(distance / rayleigh_range)
    )
    actual, *_ = scaledASP(
        field, distance, wavelength, pitch, scale * pitch, exactSolution=True
    )
    error = np.linalg.norm(actual - expected) / np.linalg.norm(expected)
    assert error < 1e-5, f"Relative scaled Gaussian field error={error:.6g}"


def test_scaled_asp_propagates_every_object_probe_mode():
    """Identical beams in every mode must receive the single-mode propagation."""
    size, pitch, wavelength, distance = 64, 4e-6, 532e-9, 0.01
    coordinates = (np.arange(size) - size // 2) * pitch
    x, y = np.meshgrid(coordinates, coordinates)
    field = np.exp(-(x**2 + y**2) / (24e-6)**2).astype(complex)
    params = SimpleNamespace(fftshiftSwitch=False, propagatorType="scaledASP")
    reconstruction = SimpleNamespace(
        esw=field, nlambda=1, nosm=1, npsm=1, Np=size,
        zo=distance, wavelength=wavelength, dxo=pitch, dxd=1.5 * pitch,
    )
    _, expected = propagate_scaledASP(field, params, reconstruction)
    fields = np.tile(field, (1, 2, 3, 1, 1, 1))
    reconstruction.esw = fields
    reconstruction.nosm, reconstruction.npsm = 2, 3
    _, actual = propagate_scaledASP(fields, params, reconstruction)
    for object_mode in range(2):
        for probe_mode in range(3):
            assert_allclose(
                actual[0, object_mode, probe_mode, 0], expected.squeeze(),
                rtol=1e-6, atol=1e-8,
            )


@pytest.mark.parametrize("scale,distance", [(2.0, 0.001), (0.75, 0.02)])
def test_scaled_asp_backward_is_adjoint_with_filtering(scale, distance):
    """Backward propagation is the discrete adjoint, even when masks remove energy."""
    size, pitch, wavelength = 64, 4e-6, 532e-9
    rng = np.random.default_rng(42)
    source = rng.normal(size=(size, size)) + 1j * rng.normal(size=(size, size))
    detector = rng.normal(size=(size, size)) + 1j * rng.normal(size=(size, size))
    params = SimpleNamespace(fftshiftSwitch=False, propagatorType="scaledASP")
    reconstruction = SimpleNamespace(
        esw=source, nlambda=1, nosm=1, npsm=1, Np=size,
        zo=distance, wavelength=wavelength, dxo=pitch, dxd=scale * pitch,
    )
    _, forward = propagate_scaledASP(source, params, reconstruction)
    _, backward = propagate_scaledASP_inv(detector, params, reconstruction)
    lhs, rhs = np.vdot(forward, detector), np.vdot(source, backward)
    error = abs(lhs - rhs) / (np.linalg.norm(source) * np.linalg.norm(detector))
    assert error < 1e-12
    assert np.linalg.norm(forward)**2 < 0.9 * np.linalg.norm(source)**2


def test_scaled_asp_frequency_cutoff_filters_plane_wave():
    """At equal pitches the mask retains a low-frequency wave and rejects a high one."""
    size, pitch, wavelength, distance = 64, 4e-6, 532e-9, 0.02
    x = np.arange(size) - size // 2
    # Cutoff is about 12030/m: bins 1 and 5 lie below and above it.
    for cycles in (1, 5):
        field = np.broadcast_to(np.exp(2j * np.pi * cycles * x / size), (size, size))
        phase = -np.pi * wavelength * distance * (cycles / (size * pitch))**2
        expected = field * np.exp(1j * phase)
        unlimited, *_ = scaledASP(field, distance, wavelength, pitch, pitch, bandlimit=False)
        limited, *_ = scaledASP(field, distance, wavelength, pitch, pitch, bandlimit=True)
        assert_allclose(unlimited, expected, rtol=1e-12, atol=1e-12)
        assert_allclose(limited, expected if cycles == 1 else 0, rtol=1e-12, atol=1e-12)


def test_scaled_asp_spatial_cutoff_filters_displaced_beam():
    """An off-axis Gaussian outside the source chirp's sampling region is removed."""
    size, pitch, wavelength, distance = 128, 4e-6, 532e-9, 0.001
    coordinates = (np.arange(size) - size // 2) * pitch
    x, y = np.meshgrid(coordinates, coordinates)
    field = np.exp(-((x - 100e-6)**2 + y**2) / (12e-6)**2).astype(complex)
    # For scale=2 the spatial cutoff radius is 66.5 um. The frequency
    # cutoff exceeds all FFT bins, isolating the effect of the spatial mask.
    limited, *_ = scaledASP(field, distance, wavelength, pitch, 2 * pitch)
    unlimited, *_ = scaledASP(field, distance, wavelength, pitch, 2 * pitch, bandlimit=False)
    power = np.linalg.norm(field)**2
    assert np.linalg.norm(limited)**2 / power < 1e-6
    assert_allclose(np.linalg.norm(unlimited)**2 / power, 1, rtol=1e-12)


def test_aspw_bandlimit_controls_sampling_cutoff():
    """A propagating plane wave outside the sampling cutoff is optional to retain."""
    size, pitch, wavelength, distance = 64, 4e-6, 532e-9, 0.02
    length = size * pitch
    coordinates = np.arange(size) - size // 2
    _, x = np.meshgrid(coordinates, coordinates, indexing="ij")
    # Five cycles across the window: f=19531/m, above the sampling cutoff
    # (~12030/m), but well below the propagating-wave limit 1/wavelength.
    frequency = 5 / length
    field = np.exp(2j * np.pi * 5 * x / size)
    phase = 2 * np.pi * distance / wavelength * np.sqrt(
        1 - (wavelength * frequency)**2
    )
    limited, _ = aspw(field, distance, wavelength, length, bandlimit=True)
    unlimited, _ = aspw(field, distance, wavelength, length, bandlimit=False)
    assert_allclose(limited, 0, atol=1e-12)
    assert_allclose(unlimited, field * np.exp(1j * phase), rtol=1e-9, atol=0)
