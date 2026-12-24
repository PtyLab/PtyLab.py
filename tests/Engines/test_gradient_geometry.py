"""Checks for estimating scan positions and the propagation distance with Torch."""

from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from PtyLab import DummyMonitor, ExperimentalData, Params, Reconstruction
from PtyLab.Engines.GradientEngine import (
    GradientEngine,
    KernelPropagator,
    PtychographyModel,
    SharedProbe,
    blind_recipe,
)
from PtyLab.Engines.GradientEngine.models import fourier_shift
from PtyLab.Operators.Operators import object2detector

PROPAGATORS = ["Fraunhofer", "Fresnel", "ASP", "scaledASP"]
N, NO = 32, 64  # probe and object pixels
WAVELENGTH, DXD = 632.8e-9, 72e-6


def analytic_object(rows, cols):
    """Smooth object known at every point, so sub-pixel patches are exact."""
    phase = 0.8 * np.sin(0.31 * rows + 0.12 * cols) + 0.6 * np.cos(0.43 * cols)
    return (0.8 + 0.2 * np.sin(0.27 * rows - 0.38 * cols)) * np.exp(1j * phase)


def analytic_probe(rows, cols):
    return np.exp(-(rows**2 + cols**2) / 24 + 0.02j * rows**2 + 0.1j * cols)


def pixel_size(propagator, zo):
    """The detector pixel fixes the object pixel only with a single FFT."""
    if propagator in ("Fraunhofer", "Fresnel"):
        return WAVELENGTH * zo / (N * DXD)
    return DXD if propagator == "ASP" else 0.7 * DXD


def start_distance(propagator):
    # Long enough for near-field patterns that change with the distance.
    return 0.01 if propagator in ("Fraunhofer", "Fresnel") else 0.15


def reference_frames(propagator, encoder, zo) -> np.ndarray:
    """NumPy patterns: analytic patches at exact positions, PtyLab's propagators."""
    dx = pixel_size(propagator, zo)
    params = Params()
    params.propagatorType = propagator
    y, x = np.mgrid[:N, :N] - N // 2
    frames = []
    for row, col in encoder / dx + NO // 2:
        esw = analytic_object(y + row, x + col) * analytic_probe(y, x)
        geometry: Any = SimpleNamespace(
            Np=N, dxp=dx, dxo=dx, dxd=DXD, zo=zo, Lp=N * dx, wavelength=WAVELENGTH,
            nlambda=1, nosm=1, npsm=1, nslice=1, esw=esw.reshape(1, 1, 1, 1, N, N),
        )  # fmt: skip
        field = object2detector(geometry.esw, params, geometry)[1]
        frames.append(np.squeeze(abs(field) ** 2))
    return np.array(frames)


def scan(propagator, frames=16):
    rng = np.random.default_rng(4)
    pixels = 9 * (2 * rng.random((frames, 2)) - 1)
    return pixels * pixel_size(propagator, start_distance(propagator))


def make_engine(propagator="Fraunhofer", position_error=0.0, distance_error=0.0):
    """Engine that starts from the true object and probe, but a wrong geometry."""
    zo, encoder = start_distance(propagator), scan(propagator)
    data = ExperimentalData(operationMode="CPM")
    data.wavelength, data.dxd = WAVELENGTH, DXD
    data.zo = zo * (1 + distance_error)
    data.ptychogram = 1e3 * reference_frames(propagator, encoder, zo).astype(np.float32)
    dx = pixel_size(propagator, data.zo)
    errors = np.random.default_rng(1).normal(size=encoder.shape)
    data.encoder = encoder + position_error * dx * errors
    data.entrancePupilDiameter = 10 * dx
    data.spectralDensity = data.theta = None
    data._setData()
    params = Params()
    params.propagatorType = propagator
    r = Reconstruction(data, params)
    r.dxp, r.No = dx, NO
    r.npsm = r.nosm = r.nlambda = r.nslice = 1
    r.initialObject, r.initialProbe = "ones", "circ"
    r.initializeObjectProbe()
    y, x = np.mgrid[:NO, :NO]
    r.object[...] = analytic_object(y, x)
    y, x = np.mgrid[:N, :N] - N // 2
    r.probe[...] = np.sqrt(1e3) * analytic_probe(y, x)
    engine = GradientEngine(r, data, params, DummyMonitor())
    engine.device = "cpu"
    return engine, encoder, zo


def rms(values):
    return np.sqrt(np.mean(np.square(values)))


def test_fourier_shift_moves_a_field_by_a_fraction_of_a_pixel():
    y, x = np.mgrid[:N, :N] - N // 2
    field = torch.tensor(analytic_probe(y, x))[None]
    shift = torch.tensor([[0.3, -0.45], [2.0, -1.0]])
    shifted = fourier_shift(field, shift).numpy()
    np.testing.assert_allclose(shifted[0], analytic_probe(y - 0.3, x + 0.45), atol=1e-4)
    np.testing.assert_allclose(
        shifted[1], np.roll(field[0], (2, -1), (0, 1)), atol=1e-7
    )


@pytest.mark.parametrize("propagator", PROPAGATORS)
def test_prediction_matches_ptylab_at_the_changed_geometry(propagator):
    # The model starts at a wrong distance and wrong positions; its two
    # corrections must give what PtyLab computes for the true geometry.
    encoder, zo = scan(propagator), start_distance(propagator)
    change = 0.03
    start, dx = zo / (1 + change), pixel_size(propagator, zo / (1 + change))
    offsets = np.random.default_rng(2).normal(size=encoder.shape)
    y, x = np.mgrid[:NO, :NO]
    obj = analytic_object(y, x)[None, None, None, None]
    y, x = np.mgrid[:N, :N] - N // 2
    probe = SharedProbe(analytic_probe(y, x)[None, None, None, None])
    model = PtychographyModel(obj, probe, np.zeros((len(encoder), 2)))
    geometry = SimpleNamespace(
        Np=N, dxp=dx, dxo=dx, dxd=DXD, zo=start, Lp=N * dx, wavelength=WAVELENGTH
    )
    model.set_propagation(KernelPropagator(geometry, propagator))
    model.set_geometry(encoder / dx - offsets)
    with torch.no_grad():
        model.position_offsets.copy_(torch.tensor(offsets))
        model.distance.fill_(change)
        actual = model(torch.arange(len(encoder))).numpy()
    expected = reference_frames(propagator, encoder, zo)
    assert np.abs(actual - expected).max() < 2e-3 * expected.max()


@pytest.mark.parametrize("propagator", PROPAGATORS)
def test_geometry_gradients_match_finite_differences(propagator):
    engine, _, _ = make_engine(propagator, 0.3, 0.01)
    engine.parameters = {"positions": {"lr": 0.01}, "distance": {"lr": 1e-3}}
    engine.prepareReconstruction()
    model = engine.model
    model.object.data = model.object.data.to(torch.complex128)
    model.probe.field.data = model.probe.field.data.to(torch.complex128)
    names = ("position_offsets", "distance")
    start = (torch.full((16, 2), 0.05).double(), torch.tensor(0.002).double())

    def predict(*values):
        changed = dict(zip(names, values))
        return torch.func.functional_call(model, changed, (torch.arange(3),))

    values = tuple(v.requires_grad_() for v in start)
    assert torch.autograd.gradcheck(predict, values, fast_mode=True, atol=1e-3)


@pytest.mark.parametrize("propagator", PROPAGATORS)
def test_wrong_distance_is_recovered(propagator):
    engine, _, zo = make_engine(propagator)
    r = engine.reconstruction
    # Same recorded scan, wrong distance; the object pixel follows for a single FFT.
    dxp = r.dxp
    r.zo = 1.01 * zo
    r.dxp = pixel_size(propagator, r.zo)
    engine.parameters = {"distance": {"lr": 3e-4}}
    engine.numIterations = 200
    engine.reconstruct()
    assert abs(r.zo / zo - 1) < 1e-3
    assert r.dxp == pytest.approx(dxp, rel=1e-3)


@pytest.mark.parametrize("propagator", ["ASP", "scaledASP"])
def test_positions_and_distance_are_recovered_together(propagator):
    engine, encoder, zo = make_engine(propagator, 0.7, 0.01)
    r, dxp = engine.reconstruction, engine.reconstruction.dxp
    engine.parameters = {"positions": {"lr": 0.02}, "distance": {"lr": 3e-4}}
    engine.numIterations = 200
    engine.reconstruct()
    assert abs(r.zo / zo - 1) < 2e-3
    assert rms((r.encoder_corrected - encoder) / r.dxo) < 0.03
    assert r.dxp == dxp  # chosen freely for these propagators


def test_positions_are_recovered_with_and_without_batches():
    results = []
    for size in ("full", 5):
        engine, encoder, _ = make_engine(position_error=0.7)
        engine.parameters = {"positions": {"lr": 0.02}}
        engine.numIterations, engine.batchSize = 200, size
        engine.reconstruct()
        r = engine.reconstruction
        assert rms((r.encoder_corrected - encoder) / r.dxo) < 0.03
        results.append(r.encoder_corrected / r.dxo)
    np.testing.assert_allclose(*results, atol=1e-2)
    # The recorded encoder is data and stays as it was.
    assert rms(engine.experimentalData.encoder - r.encoder_corrected) > 0


def test_next_run_continues_from_the_estimated_geometry():
    engine, _, _ = make_engine("Fresnel", 0.5, 0.01)
    r = engine.reconstruction
    selection = {"positions": {"lr": 0.02}, "distance": {"lr": 3e-4}}
    engine.parameters, engine.numIterations = selection, 20
    engine.reconstruct()
    indices = torch.arange(16)
    predicted = engine.model(indices).detach()
    encoder, zo = r.encoder_corrected.copy(), r.zo
    state = engine.snapshot()
    np.testing.assert_array_equal(state["encoder_corrected"], encoder)
    assert state["zo"] == zo

    # Not selected any more: fixed, but still the sub-pixel positions.
    engine.parameters, engine.numIterations = {"object": {"lr": 1e-12}}, 1
    engine.reconstruct()
    np.testing.assert_array_equal(r.encoder_corrected, encoder)
    assert r.zo == zo
    actual = engine.model(indices).detach()
    torch.testing.assert_close(actual, predicted, rtol=1e-3, atol=1e-2)


def test_geometry_edited_between_runs_is_used():
    engine, encoder, _ = make_engine("Fresnel", 0.5)
    engine.parameters, engine.numIterations = {"positions": {"lr": 0.02}}, 2
    engine.reconstruct()
    r = engine.reconstruction
    r.encoder_corrected = encoder.copy()
    engine.parameters = {"object": {"lr": -1.0}}  # rejected before the first step
    with pytest.raises(ValueError):
        engine.reconstruct()
    np.testing.assert_array_equal(r.encoder_corrected, encoder)


def test_without_geometry_parameters_positions_stay_rounded():
    engine, _, _ = make_engine()
    before = engine.reconstruction.encoder_corrected.copy()
    engine.numIterations = 1
    engine.reconstruct()
    assert engine.model.scan is None
    names = {name for name, _ in engine.model.named_parameters()}
    assert names == {"object", "probe.field"}
    np.testing.assert_array_equal(engine.reconstruction.encoder_corrected, before)


def test_offsets_keep_what_the_data_fix_and_stay_on_the_object():
    engine, _, _ = make_engine()
    everything = {
        name: {"lr": 0.01} for name in ("object", "probe", "positions", "distance")
    }
    engine.parameters = everything
    engine.prepareReconstruction()
    model = engine.model
    with torch.no_grad():
        model.position_offsets.copy_(0.1 * model.scan + 0.4)
    model.constrain_geometry()
    # A common shift and a common scale belong to the object and the distance.
    assert model.position_offsets.abs().max() < 1e-5
    with torch.no_grad():
        model.position_offsets[0] = 1e3
        model.position_offsets[1] = -1e3
    model.constrain_geometry()
    origins = model.scan_positions().round()
    assert origins.min() >= 0 and origins.max() <= NO - N


def test_update_per_batch_takes_one_geometry_step_per_scan():
    engine, _, _ = make_engine(position_error=0.5)
    engine.parameters = {"object": {"lr": 0.01}, "positions": {"lr": 0.02}}
    engine.updatePerBatch, engine.batchSize = True, 4
    engine.numIterations = 3
    engine.reconstruct()
    state = engine.optimizer.state
    assert state[engine.model.object]["step"] == 12
    assert state[engine.model.position_offsets]["step"] == 3
    # Every frame moved, also those of the first batches.
    assert (engine.model.position_offsets.abs().sum(dim=1) > 0).all()


def test_geometry_in_the_recipe_and_with_relaxed_probes():
    engine, _, _ = make_engine(position_error=0.5)
    phases = blind_recipe(6)
    phases[1].parameters["positions"] = {"lr": 0.02}
    engine.reconstruct(phases=phases)
    engine.relaxProbe()
    engine.parameters = {"probe": {"lr": 0.01}, "positions": {"lr": 0.02}}
    engine.numIterations = 2
    before = engine.reconstruction.encoder_corrected.copy()
    engine.reconstruct()
    assert np.isfinite(engine.reconstruction.error).all()
    assert not np.array_equal(engine.reconstruction.encoder_corrected, before)


def test_unsupported_combinations_are_named():
    engine, _, _ = make_engine()
    engine.parameters = {"positions": {"lr": 0.02}}
    engine.optimizerType = "preconditioned"
    with pytest.raises(ValueError, match="adam"):
        engine.reconstruct()
    engine.optimizerType = "adam"
    engine.parameters = {"position": {"lr": 0.02}}
    with pytest.raises(KeyError, match="positions, distance"):
        engine.reconstruct()
    engine.params.positionCorrectionSwitch = True
    with pytest.raises(NotImplementedError, match='"positions"'):
        engine.reconstruct()
