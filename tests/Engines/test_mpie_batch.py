"""mPIE with batchSize > 1: one position reproduces the sequential step, and batches converge.

The batched update sums numerators and denominators over the batch, so for a
single position it must be exactly `objectPatchUpdate` and `probeUpdate`.
"""

import logging

import numpy as np
import pytest

from PtyLab import Engines, easyInitialize
from PtyLab.utils.gpuUtils import CP_AVAILABLE, asNumpyArray, cp

HAS_GPU = CP_AVAILABLE and cp.cuda.is_available()


def _engine(gpu=False, npsm=3):
    """mPIE on the small simulated dataset, prepared for updates but not iterated."""
    logging.disable(logging.WARNING)
    data, rec, params, monitor, _ = easyInitialize("example:simulation_cpm")
    logging.disable(logging.NOTSET)
    params.gpuSwitch = gpu
    params.propagatorType = "Fresnel"
    rec.npsm = npsm
    np.random.seed(0)
    rec.initializeObjectProbe()
    engine = Engines.mPIE(rec, data, params, monitor)
    # zero iterations: moves data to the device, fftshifts and allocates buffers
    engine.numIterations = 0
    engine.reconstruct()
    if gpu:
        engine._move_data_to_gpu()
    return engine


def _rel(a, b):
    a, b = asNumpyArray(a), asNumpyArray(b)
    return np.linalg.norm(a - b) / np.linalg.norm(a)


@pytest.mark.parametrize(
    "gpu",
    [
        False,
        pytest.param(True, marks=pytest.mark.skipif(not HAS_GPU, reason="no CUDA GPU")),
    ],
)
def test_one_position_batch_is_the_sequential_step(gpu):
    sequential, batched = _engine(gpu), _engine(gpu)
    j = 7
    np.random.seed(1)
    sequential._updatePosition(0, j)
    np.random.seed(1)
    batched._updateBatch(np.array([j]))

    s, b = sequential.reconstruction, batched.reconstruction
    assert _rel(s.object, b.object) < 1e-6
    assert _rel(s.probe, b.probe) < 1e-6
    assert _rel(s.detectorError[j], b.detectorError[j]) < 1e-6


def test_batched_reconstruction_reduces_the_error():
    engine = _engine(npsm=1)
    engine.batchSize = 8
    engine.numIterations = 5
    engine.reconstruct()
    error = engine.reconstruction.error
    assert np.all(np.isfinite(error))
    assert error[-1] < error[0]


@pytest.mark.skipif(not HAS_GPU, reason="no CUDA GPU")
def test_batched_gpu_agrees_with_cpu():
    results = []
    for gpu in (False, True):
        engine = _engine(gpu, npsm=2)
        engine.batchSize = 8
        engine.numIterations = 2
        np.random.seed(2)
        engine.reconstruct()
        results.append(engine.reconstruction)
    cpu, gpu = results
    assert _rel(cpu.object, gpu.object) < 1e-3
    assert _rel(cpu.probe, gpu.probe) < 1e-3


def test_batched_refuses_switches_it_does_not_implement():
    engine = _engine(npsm=1)
    engine.batchSize = 4
    engine.params.positionCorrectionSwitch = True
    with pytest.raises(ValueError, match="positionCorrectionSwitch"):
        engine.reconstruct()
