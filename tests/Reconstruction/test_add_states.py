"""Continuing a reconstruction with more probe modes, object states or slices."""

import numpy as np
import pytest

from PtyLab.Engines.mPIE import mPIE
from PtyLab.ExperimentalData.ExperimentalData import ExperimentalData
from PtyLab.Monitor.Monitor import DummyMonitor
from PtyLab.Params.Params import Params
from PtyLab.Reconstruction.Reconstruction import NEW_STATE_POWER, Reconstruction


@pytest.fixture
def setup(generate_simu_hdf5):
    data = ExperimentalData(str(generate_simu_hdf5), operationMode="CPM")
    params = Params()
    params.gpuSwitch = False
    params.propagatorType = "Fraunhofer"
    params.positionOrder = "sequential"
    reconstruction = Reconstruction(data, params)
    np.random.seed(0)
    reconstruction.initializeObjectProbe()  # npsm = nosm = 1
    return data, params, reconstruction


def test_new_probe_modes_keep_the_power_and_start_orthogonal(setup):
    _, _, reconstruction = setup
    old = reconstruction.probe.copy()
    reconstruction.addProbeModes = 4
    probe = reconstruction.probe
    assert probe.shape == (1, 1, 4, 1, reconstruction.Np, reconstruction.Np)
    assert reconstruction.npsm == 4 and probe.dtype == old.dtype
    # Total power unchanged; the three new modes hold NEW_STATE_POWER of it.
    powers = np.sum(np.abs(probe[0, 0, :, 0]) ** 2, axis=(-2, -1))
    total = np.sum(np.abs(old) ** 2)
    assert powers.sum() == pytest.approx(total, rel=1e-5)
    assert powers[1:].sum() == pytest.approx(NEW_STATE_POWER * total, rel=1e-5)
    # Mode 1 is the old estimate, scaled.
    np.testing.assert_allclose(
        probe[0, 0, 0, 0], np.sqrt(1 - NEW_STATE_POWER) * old[0, 0, 0, 0], rtol=1e-5
    )
    # New modes: the amplitude of mode 1, only the phase differs per pixel.
    first = np.abs(old[0, 0, 0, 0])
    for k in (1, 2, 3):
        ratio = np.abs(probe[0, 0, k, 0])[first > 0] / first[first > 0]
        np.testing.assert_allclose(ratio, ratio[0], rtol=1e-4)
    # The random phase makes them far from a copy of mode 1 (overlap 1). The
    # overlap shrinks like 1/sqrt(lit pixels), so the bound holds for small data.
    modes = probe[0, 0, :, 0].reshape(4, -1)
    overlap = np.abs(modes[1:] @ modes[0].conj()) / (
        np.linalg.norm(modes[1:], axis=1) * np.linalg.norm(modes[0])
    )
    assert overlap.max() < 0.5


def test_same_count_does_nothing_and_fewer_is_refused(setup):
    _, _, reconstruction = setup
    reconstruction.addProbeModes = 3
    probe = reconstruction.probe.copy()
    reconstruction.addProbeModes = 3  # a re-run notebook cell
    np.testing.assert_array_equal(reconstruction.probe, probe)
    with pytest.raises(ValueError):
        reconstruction.addProbeModes = 2


def test_new_object_states_keep_the_power_per_pixel(setup):
    _, _, reconstruction = setup
    old = reconstruction.object.copy()
    reconstruction.addObjectStates = 2
    assert reconstruction.object.shape[1] == 2 and reconstruction.nosm == 2
    # From one state, every pixel keeps sum_a |O_a|^2 (the new state has |O_1|).
    np.testing.assert_allclose(
        np.sum(np.abs(reconstruction.object) ** 2, axis=1),
        np.sum(np.abs(old) ** 2, axis=1),
        rtol=1e-5,
    )


def test_mpie_continues_with_more_modes(setup):
    data, params, reconstruction = setup
    engine = mPIE(reconstruction, data, params, DummyMonitor())
    engine.numIterations = 2
    engine.reconstruct()
    reconstruction.addProbeModes = 3
    # The same engine: its momentum was resized with the probe.
    assert reconstruction.probeMomentum.shape == reconstruction.probe.shape
    engine.reconstruct()
    # A new engine sizes its momentum from the current probe.
    engine = mPIE(reconstruction, data, params, DummyMonitor())
    engine.numIterations = 2
    engine.reconstruct()
    assert reconstruction.probe.shape[2] == 3
    assert np.isfinite(reconstruction.error).all()


def test_before_initialization_it_only_sets_the_counts(generate_simu_hdf5):
    data = ExperimentalData(str(generate_simu_hdf5), operationMode="CPM")
    reconstruction = Reconstruction(data, Params())
    reconstruction.addProbeModes = 3
    reconstruction.addObjectStates = 2
    reconstruction.initializeObjectProbe()
    assert reconstruction.probe.shape[2] == 3 and reconstruction.object.shape[1] == 2
    assert reconstruction.addProbeModes == 3  # reads back the number of modes


def test_new_states_are_reproducible_and_leave_np_random_alone(setup):
    _, _, reconstruction = setup
    start = reconstruction.probe.copy()

    def grow(seed):
        reconstruction.probe = start.copy()
        reconstruction.npsm = 1
        reconstruction.newStateSeed = seed
        reconstruction.addProbeModes = 3
        return reconstruction.probe.copy()

    np.random.seed(5)
    expected_draw = np.random.rand()
    np.random.seed(5)
    first = grow(0)
    assert np.random.rand() == expected_draw  # global state untouched
    np.testing.assert_array_equal(grow(0), first)
    assert not np.allclose(grow(1), first)


def test_new_slices_keep_the_object_and_start_transparent(setup):
    _, _, reconstruction = setup
    old = reconstruction.object.copy()
    reconstruction.addObjectSlices = 2
    np.testing.assert_array_equal(reconstruction.object[:, :, :, :1], old)
    np.testing.assert_array_equal(reconstruction.object[:, :, :, 1:], 1)


def test_e3pie_continues_from_mpie_with_more_slices(setup):
    from PtyLab.Engines.e3PIE import e3PIE

    data, params, reconstruction = setup
    engine = mPIE(reconstruction, data, params, DummyMonitor())
    engine.numIterations = 2
    engine.reconstruct()
    reconstruction.dz = 1e-4
    reconstruction.refrIndex = 1.0
    reconstruction.addObjectSlices = 2
    engine = e3PIE(reconstruction, data, params, DummyMonitor())
    engine.numIterations = 2
    engine.reconstruct()
    assert np.isfinite(reconstruction.error).all()
