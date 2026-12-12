import logging
import warnings

import numpy as np
import pytest

import PtyLab
from PtyLab.Params.Params import _check_gpu_availability
from PtyLab.utils.gpuUtils import cp

# Ask the library the same question it asks itself when it sets gpuSwitch, so a
# test can never disagree with the code path it is exercising.
HAS_GPU = bool(_check_gpu_availability())


@pytest.fixture
def engine_setup():
    experimentalData, reconstruction, params, monitor, ePIE_engine = PtyLab.easyInitialize(
        "example:simulation_cpm", operationMode="CPM"
    )
    return reconstruction, ePIE_engine


def test_move_data_to_cpu(engine_setup):
    reconstruction, ePIE_engine = engine_setup
    ePIE_engine.reconstruction.logger.setLevel(logging.DEBUG)
    ePIE_engine._move_data_to_cpu()
    ePIE_engine._move_data_to_cpu()
    assert type(ePIE_engine.reconstruction.object) is np.ndarray


@pytest.mark.skipif(not HAS_GPU, reason="no GPU available")
def test_move_data_to_gpu(engine_setup):
    reconstruction, ePIE_engine = engine_setup
    ePIE_engine.reconstruction.logger.setLevel(logging.DEBUG)
    ePIE_engine._move_data_to_gpu()
    ePIE_engine._move_data_to_gpu()
    assert type(ePIE_engine.reconstruction.object) is cp.ndarray


def test_position_correction_keeps_the_complex_correlation(engine_setup):
    # The cross-correlation per trial shift is complex; storing it in a real array
    # dropped the imaginary part (NumPy ComplexWarning) before its magnitude was taken.
    reconstruction, ePIE_engine = engine_setup
    params = ePIE_engine.params
    params.gpuSwitch = False
    params.positionCorrectionSwitch = True
    # ePIE does not call positionCorrection; mPIE does
    engine = PtyLab.Engines.mPIE(
        reconstruction, ePIE_engine.experimentalData, params, ePIE_engine.monitor
    )
    # position correction starts after startAtIteration (set to 1 by the engine)
    engine.numIterations = 3
    with warnings.catch_warnings():
        warnings.simplefilter("error", np.exceptions.ComplexWarning)
        engine.reconstruct()


def test_com_stabilization_centres_the_total_probe_intensity(engine_setup):
    # A weak centred mode 0 next to a strong mode 1 six pixels to the right: the
    # beam's centre of mass is ~6 pixels off, so probe and object roll back by 6.
    # Centring on mode 0 alone (the old behaviour) would not move anything.
    reconstruction, ePIE_engine = engine_setup
    ePIE_engine.params.momentumAcceleration = False
    Np = reconstruction.Np
    r2 = (np.arange(Np) - Np // 2) ** 2
    rows = np.exp(-r2 / 50.0)[:, None]
    cols_centre = np.exp(-r2 / 50.0)[None, :]
    cols_right = np.roll(cols_centre, 6, axis=-1)
    probe = np.zeros((1, 1, 2, 1, Np, Np), dtype=np.complex64)
    probe[0, 0, 0, 0] = 0.1 * rows * cols_centre
    probe[0, 0, 1, 0] = rows * cols_right
    reconstruction.probe = probe
    object_before = reconstruction.object.copy()

    ePIE_engine.comStabilization()

    strong = abs(reconstruction.probe[0, 0, 1, 0])
    assert np.unravel_index(strong.argmax(), strong.shape) == (Np // 2, Np // 2)
    np.testing.assert_array_equal(
        reconstruction.object, np.roll(object_before, -6, axis=-1)
    )


def test_com_stabilization_leaves_a_centred_probe_in_place(engine_setup):
    # A probe exactly at the fft2c centre (Np // 2) must not move. The old
    # linspace grid put its centre half a pixel off and rolled it by one pixel
    # back and forth on every call.
    reconstruction, ePIE_engine = engine_setup
    ePIE_engine.params.momentumAcceleration = False
    Np = reconstruction.Np
    r2 = (np.arange(Np) - Np // 2) ** 2
    probe = np.exp(-(r2[:, None] + r2[None, :]) / 50.0).astype(np.complex64)
    reconstruction.probe = probe[None, None, None, None].copy()
    object_before = reconstruction.object.copy()
    for _ in range(3):
        ePIE_engine.comStabilization()
    np.testing.assert_array_equal(reconstruction.probe[0, 0, 0, 0], probe)
    np.testing.assert_array_equal(reconstruction.object, object_before)
