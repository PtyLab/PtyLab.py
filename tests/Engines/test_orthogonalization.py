"""Device-independence tests for the mode orthogonalization constraint.

``purityProbe``/``purityObject`` are derived from the eigenvalues returned by
``orthogonalizeModes``, which are a cupy array on the GPU path but a numpy array
whenever the GPU eigendecomposition falls back to the CPU. Anything downstream
that assumes one of the two (e.g. calling ``.get()``) breaks on the other, so
these tests run the constraint on both devices and pin the host-side type.
"""

import logging

import numpy as np
import pytest

from PtyLab.Engines.mPIE import mPIE
from PtyLab.ExperimentalData.ExperimentalData import ExperimentalData
from PtyLab.Monitor.Monitor import DummyMonitor
from PtyLab.Params.Params import Params, _check_gpu_availability
from PtyLab.Reconstruction.Reconstruction import Reconstruction
from PtyLab.utils.gpuUtils import asNumpyArray, cp
from PtyLab.utils.utils import orthogonalizeModes

# Ask the library the same question it asks itself when it sets gpuSwitch, so a
# test can never disagree with the code path it is exercising.
HAS_GPU = bool(_check_gpu_availability())

SEED = 20240607


def run_orthogonalized(dataset, nosm, npsm, gpu, iterations=2):
    """Run mPIE with the orthogonalization constraint on at every iteration."""
    data = ExperimentalData(str(dataset), operationMode="CPM")
    params = Params()
    params.gpuSwitch = gpu
    params.propagatorType = "Fraunhofer"
    params.positionOrder = "sequential"
    params.orthogonalizationSwitch = True
    params.orthogonalizationFrequency = 1

    reconstruction = Reconstruction(data, params)
    reconstruction.nosm = nosm
    reconstruction.npsm = npsm

    np.random.seed(SEED)
    reconstruction.initializeObjectProbe()

    engine = mPIE(reconstruction, data, params, DummyMonitor())
    engine.numIterations = iterations
    np.random.seed(SEED)
    engine.reconstruct()

    return reconstruction


@pytest.mark.parametrize(
    "gpu", [False, pytest.param(True, marks=pytest.mark.skipif(not HAS_GPU, reason="no GPU available"))]
)
def test_probe_purity_is_a_host_float(generate_simu_hdf5, gpu):
    reconstruction = run_orthogonalized(generate_simu_hdf5, nosm=1, npsm=3, gpu=gpu)

    assert isinstance(reconstruction.purityProbe, float)
    assert 0.0 < reconstruction.purityProbe <= 1.0
    assert len(reconstruction.purityProbeHist) == 2
    assert all(isinstance(purity, float) for purity in reconstruction.purityProbeHist)


@pytest.mark.parametrize(
    "gpu", [False, pytest.param(True, marks=pytest.mark.skipif(not HAS_GPU, reason="no GPU available"))]
)
def test_object_purity_is_a_host_float(generate_simu_hdf5, gpu):
    reconstruction = run_orthogonalized(generate_simu_hdf5, nosm=2, npsm=1, gpu=gpu)

    assert isinstance(reconstruction.purityObject, float)
    assert 0.0 < reconstruction.purityObject <= 1.0


def test_orthogonalized_modes_are_orthogonal():
    """The modes that come out have to actually be mutually orthogonal."""
    rng = np.random.default_rng(3)
    p = (rng.normal(size=(4, 32, 32)) + 1j * rng.normal(size=(4, 32, 32))).astype(
        np.complex64
    )

    modes, normalizedEigenvalues, _ = orthogonalizeModes(p, method="snapShots")

    gram = modes.reshape(4, -1).conj() @ modes.reshape(4, -1).T
    offdiagonal = np.abs(gram - np.diag(np.diag(gram))).max()
    assert offdiagonal / np.abs(np.diag(gram)).max() < 1e-6
    # descending, as the callers assume when they read off the dominant mode
    assert np.all(np.diff(normalizedEigenvalues) <= 0)
    assert np.isclose(np.sum(normalizedEigenvalues), 1.0)


@pytest.mark.skipif(not HAS_GPU, reason="no GPU available")
def test_device_failure_falls_back_to_the_host(caplog):
    """A device-side failure must not lose the reconstruction.

    The GPU work here fails for reasons unrelated to the data -- a CUDA install
    that cannot load a library, or a memory pool that has left cuSOLVER no
    workspace -- so the fallback has to produce the same modes, back on the
    device. ``cp.dot`` is what the device path enters first, so breaking it
    stands in for any of those; the caplog assertion is what proves the fallback
    was actually taken rather than the test passing vacuously.
    """
    rng = np.random.default_rng(3)
    p = (rng.normal(size=(4, 32, 32)) + 1j * rng.normal(size=(4, 32, 32))).astype(
        np.complex64
    )

    on_device, _, _ = orthogonalizeModes(cp.asarray(p), method="snapShots")

    original_dot = cp.dot
    cp.dot = lambda *args, **kwargs: (_ for _ in ()).throw(
        RuntimeError("simulated device failure")
    )
    try:
        with caplog.at_level(logging.WARNING):
            fallback, _, _ = orthogonalizeModes(cp.asarray(p), method="snapShots")
    finally:
        cp.dot = original_dot

    assert "rather than the GPU" in caplog.text, "the fallback did not run"
    assert isinstance(fallback, cp.ndarray), "must come back on the device"
    scale = float(np.abs(asNumpyArray(on_device)).max())
    assert np.allclose(
        asNumpyArray(on_device), asNumpyArray(fallback), rtol=1e-4, atol=1e-4 * scale
    )


def test_probe_and_object_modes_are_both_orthogonalized(generate_simu_hdf5):
    # With several probe and object modes both sets are orthogonalized (it used
    # to be the probe modes only); the predicted intensity
    # sum_kl |F(P_k O_l)|^2 does not change, since each is a unitary mixing.
    data = ExperimentalData(str(generate_simu_hdf5), operationMode="CPM")
    params = Params()
    params.gpuSwitch = False
    reconstruction = Reconstruction(data, params)
    reconstruction.nosm, reconstruction.npsm = 2, 2
    np.random.seed(SEED)
    reconstruction.initializeObjectProbe()
    # DummyMonitor is not annotated as a Monitor in the engines
    engine = mPIE(reconstruction, data, params, DummyMonitor())  # ty: ignore[invalid-argument-type]
    Np = reconstruction.Np
    rng = np.random.default_rng(SEED)

    def modes(shape):
        return (rng.standard_normal(shape) + 1j * rng.standard_normal(shape)).astype(
            np.complex64
        )

    reconstruction.probe = modes(reconstruction.probe.shape)
    reconstruction.object = modes(reconstruction.object.shape)
    # mPIE keeps momentum buffers in the same mode basis
    reconstruction.initializeObjectMomentum()
    reconstruction.initializeProbeMomentum()

    def intensity():
        patch = reconstruction.object[..., :Np, :Np]  # (1, 2, 1, 1, Np, Np)
        esw = patch * reconstruction.probe  # (1, 2, 2, 1, Np, Np)
        return np.sum(abs(np.fft.fft2(esw)) ** 2, axis=(0, 1, 2, 3))

    before = intensity()
    engine.orthogonalization()

    def overlaps(m):  # Gram matrix of the modes on axis 0
        flat = m.reshape(m.shape[0], -1)
        return flat.conj() @ flat.T

    for gram in (
        overlaps(reconstruction.probe[0, 0, :, 0]),
        overlaps(reconstruction.object[0, :, 0, 0]),
    ):
        off_diagonal = gram - np.diag(np.diag(gram))
        assert np.max(abs(off_diagonal)) < 1e-4 * np.max(abs(np.diag(gram)))
    np.testing.assert_allclose(intensity(), before, rtol=1e-3)
