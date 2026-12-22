"""Regularizers of the Torch engine, above all those applied by a proximal step."""

import math
from copy import deepcopy
from functools import partial
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from test_gradient_engine import engine  # noqa: E402,F401  (shared fixture)

from PtyLab import (  # noqa: E402
    DummyMonitor,
    ExperimentalData,
    Params,
    Reconstruction,
)
from PtyLab.Engines.GradientEngine import (  # noqa: E402
    L1,
    TV,
    GradientEngine,
    OPRProjection,
    Phase,
    ProbeCentering,
    Regularizer,
    Smoothness,
    amplitude_loss,
    blind_recipe,
    intensity_loss,
    mixed_poisson_gaussian_loss,
    object_smoothness,
    object_tv,
    poisson_loss,
)
from PtyLab.utils.utils import fft2c  # noqa: E402


def rounded_tv(model, weight, epsilon=1e-6):
    """A smooth penalty as a plain function."""
    jumps = model.object.diff(dim=-1).abs().square() + epsilon
    return weight * jumps.sqrt().mean()


class UnitDisk(Regularizer):
    """|x| <= 1 as part of the objective: only what every regularizer must write."""

    def __call__(self, model):
        return 0.0

    def prox(self, value, step):
        return value / value.abs().clamp_min(1)


# weight -> regularizer. A new regularizer gets every check of the contract
# test below from one more line here.
REGULARIZERS: dict[str, Any] = {
    "Smoothness": Smoothness,
    "function": lambda w: partial(rounded_tv, weight=w),
    "L1": L1,
    "TV": lambda w: TV(w, iterations=500),
    "UnitDisk": UnitDisk,
}


@pytest.fixture
def proximal(engine):  # noqa: F811
    """An engine that fits only the object, so the objective has one unknown."""
    engine.device = "cpu"
    engine.optimizerType = "preconditioned"
    engine.parameters = {"object": {"lr": 0.5}}
    return engine


def _data_loss(engine):  # noqa: F811
    """Return the data loss of the current model over the whole scan."""
    indices = torch.arange(len(engine.positions))
    return engine.computeLoss(
        engine.forward(indices), engine.measuredIntensities[indices]
    )


@pytest.mark.parametrize(
    "regularizer", [L1(weight=60.0), TV(weight=60.0, iterations=2000)]
)
def test_prox_is_the_minimizer(regularizer):
    # prox(z, t) minimizes F(x) = R(x) + sum |x - z|^2 / (2t). F is convex, so
    # no small change of the result may lower it.
    rng = torch.Generator().manual_seed(0)
    shape = (1, 2, 1, 1, 12, 12)  # two object states
    z = torch.randn(shape, dtype=torch.complex128, generator=rng)
    step = 0.2 + torch.rand(shape, dtype=torch.float64, generator=rng)

    def objective(x):
        penalty = regularizer(SimpleNamespace(object=x))
        return penalty + ((x - z).abs().square() / (2 * step)).sum()

    x = regularizer.prox(z, step)
    assert objective(x) < objective(z)
    for size in (1e-1, 1e-2, 1e-3):
        for _ in range(20):
            change = torch.randn(shape, dtype=torch.complex128, generator=rng)
            assert objective(x) < objective(x + size * change)


def test_l1_prox_is_a_soft_threshold_that_keeps_the_phase():
    z = torch.tensor([3 * np.exp(0.7j), 0.5j, 0.0], dtype=torch.complex128)
    step = torch.tensor([1.0, 1.0, 2.0], dtype=torch.float64)
    # threshold w t / N = 1 for the first two pixels
    x = L1(weight=3.0).prox(z, step)
    expected = torch.tensor([2 * np.exp(0.7j), 0.0, 0.0], dtype=torch.complex128)
    torch.testing.assert_close(x, expected)


@pytest.mark.parametrize("batch_size", ["full", 3])
def test_iteration_is_a_gradient_step_then_the_prox(proximal, batch_size):
    proximal.batchSize = batch_size
    proximal.preconditionerAlpha = 0.25
    proximal.regularizers = [L1(weight=4.0)]  # zeros after one step
    proximal.prepareReconstruction()
    obj = proximal.model.object
    before = obj.detach().clone()
    _data_loss(proximal).backward()  # the penalty is not part of the gradient
    gradient = obj.grad.clone()
    indices = torch.arange(len(proximal.positions))
    curvature = proximal.model.gradient_preconditioners(indices)["object"]

    proximal.runIteration(0)

    # t = lr / h with h = (0.75 D + 0.25 max D) / P, the same t in both steps
    step = 0.5 * proximal.totalPower / (0.75 * curvature + 0.25 * curvature.max())
    z = before - step * gradient
    expected = L1(weight=4.0).prox(z, step)
    assert (expected == 0).any() and (expected != 0).any()
    torch.testing.assert_close(obj.detach(), expected, rtol=1e-4, atol=1e-6)


def test_l1_reconstruction_reaches_the_optimality_condition(proximal):
    weight = 0.3
    proximal.regularizers = [L1(weight)]
    proximal.numIterations = 1000
    proximal.reconstruct()
    error = np.array(proximal.reconstruction.error)
    assert np.diff(error).max() < 1e-6  # the objective never rises (float32 noise)

    obj = proximal.model.object
    obj.grad = None
    _data_loss(proximal).backward()
    gradient, x = obj.grad, obj.detach()
    assert gradient is not None
    bound = weight / x.numel()  # w / N, the largest slope of R per pixel
    zero = x == 0
    assert 0 < zero.sum() < x.numel()  # exact zeros, which Adam never reaches
    # O = 0: |grad f| <= w / N.  O != 0: grad f = -(w / N) O / |O|.
    assert (gradient[zero].abs() <= 1.01 * bound).all()
    residual = gradient[~zero] + bound * x[~zero] / x[~zero].abs()
    assert (residual.abs() < 0.01 * bound).all()


def test_tv_reconstruction_lowers_the_objective_and_flattens(proximal):
    proximal.regularizers = [TV(weight=0.1)]
    proximal.numIterations = 300
    proximal.reconstruct()
    error = np.array(proximal.reconstruction.error)
    assert np.diff(error).max() < 1e-6
    assert error[-1] < 0.3 * error[0]


def test_two_proximal_regularizers_need_two_parameters(proximal):
    proximal.regularizers = [L1(), TV()]
    with pytest.raises(ValueError, match="L1 and TV both act on"):
        proximal.reconstruct()
    probe_limit = UnitDisk(parameter="probe")
    proximal.regularizers = [L1(weight=1.0), probe_limit]
    proximal.parameters = {"object": {"lr": 0.3}, "probe": {"lr": 0.3}}
    proximal.numIterations = 10
    proximal.reconstruct()
    assert (proximal.model.object == 0).any()
    assert proximal.model.probe.field.abs().max() <= 1 + 1e-6


@pytest.mark.parametrize("name", ["weight", "priorWeight"])
@pytest.mark.parametrize("value", [-1.0, np.inf, np.nan, True])
def test_bad_weights_are_refused(name, value):
    with pytest.raises(ValueError, match=name):
        TV(**{name: value})


def test_weight_and_priorWeight_exclude_each_other():
    with pytest.raises(ValueError, match="either weight or priorWeight"):
        TV(1e-3, priorWeight=10)
    assert TV().weight == TV(None).weight == 1e-4


def test_proximal_is_no_optimizer(proximal):
    proximal.optimizerType = "proximal"
    with pytest.raises(ValueError, match='must be "adam" or "preconditioned"'):
        proximal.reconstruct()


def test_reported_loss_is_data_plus_every_penalty(proximal):
    proximal.regularizers = [Smoothness(0.5), L1(0.3)]
    proximal.prepareReconstruction()
    model = proximal.model
    with torch.no_grad():
        expected = _data_loss(proximal) + Smoothness(0.5)(model)
        expected += 0.3 * model.object.abs().mean()
    assert proximal.runIteration(0) == pytest.approx(expected.item(), rel=1e-5)


def test_update_per_batch_steps_carry_their_share_of_the_penalty(proximal):
    class Recorder(Regularizer):
        """A penalty of constant value 5 that records its steps and moves nothing."""

        def __init__(self):
            super().__init__()
            self.steps = []

        def __call__(self, model):
            return 5.0

        def prox(self, value, step):
            self.steps.append(step.max().item())
            return value

    proximal.updatePerBatch = True
    proximal.batchSize = 1  # four steps of one frame
    plain = deepcopy(proximal)
    recorder = Recorder()
    proximal.regularizers = [recorder]
    losses = []
    for run in (proximal, plain):
        run.prepareReconstruction()
        losses.append(run.runIteration(0))
    assert losses[0] - losses[1] == pytest.approx(5.0, rel=1e-5)

    # Largest t = share lr P / (alpha max D), where the frame's D is 0.
    batch = torch.arange(1)
    curvature = proximal.model.gradient_preconditioners(batch)["object"].max()
    expected = 0.25 * 0.5 * proximal.totalPower / (0.1 * curvature)
    assert len(recorder.steps) == 4
    assert recorder.steps[0] == pytest.approx(expected.item(), rel=1e-4)


def test_a_fixed_object_is_left_alone(proximal):
    proximal.parameters = {"probe": {"lr": 0.3}}
    proximal.regularizers = [L1(weight=1.0)]
    proximal.numIterations = 2
    before = proximal.reconstruction.object.copy()
    proximal.reconstruct()
    np.testing.assert_array_equal(proximal.reconstruction.object, before)


def test_phase_sets_regularizers_and_restores_the_engine(proximal):
    proximal.optimizerType = "adam"
    own = proximal.regularizers = [Smoothness(1e-4)]
    proximal.reconstruct(
        phases=[
            Phase(2, {"object": {"lr": 0.03}}),
            Phase(20, optimizerType="preconditioned", regularizers=[L1(1.0)]),
        ]
    )
    assert (proximal.reconstruction.object == 0).any()
    assert proximal.regularizers is own and proximal.optimizerType == "adam"


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
def test_tv_on_cuda_matches_cpu(proximal):
    proximal.regularizers = [TV(weight=0.1)]
    # Two steps, so the second one starts from the stored dual. Over more steps
    # weakly lit pixels amplify float32 rounding, with or without the prox.
    proximal.numIterations = 2
    on_cuda = deepcopy(proximal)
    on_cuda.device = "cuda"
    for run in (proximal, on_cuda):
        run.reconstruct()
    np.testing.assert_allclose(
        on_cuda.reconstruction.object, proximal.reconstruction.object, atol=1e-4
    )


def _penalized_distance(regularizer, x, z, step):
    """Return R(x) + sum_k |x_k - z_k|^2 / (2 t_k), steps per pixel or per part."""
    if step.shape == z.shape:
        step = step[..., None]
    distance = torch.view_as_real(x - z).square() / (2 * step)
    return regularizer(SimpleNamespace(object=x)) + distance.sum()


@pytest.mark.parametrize("optimizer", ["adam", "preconditioned"])
@pytest.mark.parametrize("name", REGULARIZERS)
def test_contract_of_every_regularizer(proximal, name, optimizer):
    make = REGULARIZERS[name]
    rng = torch.Generator().manual_seed(0)
    shape = (1, 2, 1, 1, 10, 10)  # two object states
    z = torch.randn(shape, dtype=torch.complex128, generator=rng)
    proximal.optimizerType = optimizer
    proximal.parameters = {"object": {"lr": 0.1}}

    if name in ("Smoothness", "function"):  # applied by the gradient
        z.requires_grad_()
        value = make(1.0)(SimpleNamespace(object=z))
        (gradient,) = torch.autograd.grad(value, z)
        assert torch.isfinite(gradient).all() and gradient.abs().sum() > 0
        doubled = make(2.0)(SimpleNamespace(object=z))
        assert doubled.item() == pytest.approx(2 * value.item())
        proximal.regularizers = [make(1e-2)]
        proximal.numIterations = 5
        proximal.reconstruct()
        assert proximal.reconstruction.error[-1] < proximal.reconstruction.error[0]
        return

    # 1. No small change lowers the minimized function. A prox with a tiny step
    # brings the changed point into the set where R is finite and moves it no further.
    weight = 60.0
    step = 0.2 + torch.rand(shape, dtype=torch.float64, generator=rng)
    ratio = 1 + 2 * torch.rand((*shape, 2), dtype=torch.float64, generator=rng)
    parts = step[..., None] * ratio  # Re and Im steps differ by a factor of up to 3
    solutions = {
        "prox": (make(weight).prox(z, step), step, 0.0),
        # 5 passes are not exact: allow 1e-3 of what the step gains in total.
        "proxParts": (make(weight).proxParts(z, parts), parts, 1e-3),
    }
    for x, steps, inexact in solutions.values():
        value = _penalized_distance(make(weight), x, z, steps)
        start = make(weight).prox(z, torch.full_like(step, 1e-9))
        gain = _penalized_distance(make(weight), start, z, steps) - value
        for size in (1e-1, 1e-2, 1e-3):
            for _ in range(5):
                change = torch.randn(shape, dtype=torch.complex128, generator=rng)
                other = make(weight).prox(
                    x + size * change, torch.full_like(step, 1e-9)
                )
                other_value = _penalized_distance(make(weight), other, z, steps)
                assert value < other_value + inexact * abs(gain) + 1e-12

    # 2. Equal steps for Re and Im: both methods agree.
    equal = make(weight).proxParts(z, step[..., None].expand(*shape, 2))
    torch.testing.assert_close(equal, solutions["prox"][0], rtol=1e-6, atol=1e-6)

    # 3. One engine iteration is the optimizer's step, then the proximal step.
    plain = deepcopy(proximal)
    proximal.regularizers = [make(3.0)]
    plain.prepareReconstruction()
    before = plain.model.object.detach().clone()
    _data_loss(plain).backward()
    gradient = plain.model.object.grad.clone()
    if optimizer == "adam":
        # First step: v_hat = g^2 for each part, so t = lr / (|g| + eps).
        t = 0.1 / (torch.view_as_real(gradient).abs() + 1e-8)
    else:
        frames = torch.arange(len(plain.positions))
        curvature = plain.model.gradient_preconditioners(frames)["object"]
        t = 0.1 * plain.totalPower / (0.9 * curvature + 0.1 * curvature.max())
    plain.runIteration(0)
    after = plain.model.object.detach()
    assert not torch.equal(after, before)
    reference = make(3.0)
    if optimizer == "adam":
        expected = reference.proxParts(after, t)
    else:
        expected = reference.prox(after, t)
    proximal.prepareReconstruction()
    proximal.runIteration(0)
    assert not torch.allclose(expected, after, atol=1e-4)
    torch.testing.assert_close(
        proximal.model.object.detach(), expected, rtol=1e-3, atol=1e-5
    )


@pytest.mark.parametrize("optimizer", ["adam", "preconditioned"])
@pytest.mark.parametrize("parameter", ["object", "probe"])
def test_a_new_regularizer_needs_no_change_of_the_engine(
    proximal, optimizer, parameter
):
    limit = UnitDisk(parameter=parameter)
    proximal.optimizerType = optimizer
    proximal.parameters = {"object": {"lr": 0.05}, "probe": {"lr": 0.05}}
    proximal.regularizers = [limit]
    proximal.numIterations = 30
    free = deepcopy(proximal)
    free.regularizers = []
    for run in (proximal, free):
        run.reconstruct()
    tensors = [
        run.model.object if parameter == "object" else run.model.probe.field
        for run in (proximal, free)
    ]
    assert tensors[0].abs().max() <= 1 + 1e-6 < tensors[1].abs().max()


@pytest.mark.parametrize("values", [L1, TV, Smoothness])
def test_reported_value_is_that_of_the_chosen_parameter(proximal, values):
    penalty = values(weight=0.5, parameter="probe")
    proximal.prepareReconstruction()
    field = proximal.model.probe.field
    torch.testing.assert_close(
        penalty(proximal.model),
        values(weight=0.5)(SimpleNamespace(object=field)),
    )


def test_a_real_parameter_has_one_step_per_element(proximal):
    class Recorder(L1):
        parameter = "background"

        def prox(self, value, step):
            assert not value.is_complex() and step.shape == value.shape
            return super().prox(value, step)

        def proxParts(self, value, step):
            raise AssertionError("a real parameter has no imaginary part")

    proximal.optimizerType = "adam"
    proximal.background = np.full((8, 8), 0.05, np.float32)
    proximal.parameters = {"object": {"lr": 0.03}, "background": {"lr": 0.01}}
    proximal.regularizers = [Recorder(weight=1.0)]
    proximal.numIterations = 30
    proximal.reconstruct()
    background = proximal.model.background
    assert (background == 0).any() and (background >= 0).all()


@pytest.mark.parametrize("values", [L1, Smoothness])
def test_unknown_parameter_of_a_regularizer_is_refused(proximal, values):
    proximal.regularizers = [values(parameter="probes")]
    with pytest.raises(KeyError, match="'probes'. Available: object, probe.field"):
        proximal.reconstruct()


@pytest.mark.parametrize(
    "make, limit",
    [(lambda: L1(0.5 * 32**2), 0.01), (lambda: TV(0.3 * 31**2), 0.01)],
    ids=["L1", "TV"],
)
def test_unequal_steps_reach_the_solution_of_a_quadratic_problem(make, limit):
    # min 1/2 sum_k h_k (x_k - b_k)^2 + R(x), with about 3 times more curvature h
    # in Im than in Re, and steps t = 0.5 / h, uneven like Adam's.
    rng = torch.Generator().manual_seed(1)
    b = torch.randn(32, 32, dtype=torch.complex128, generator=rng)
    b[8:24, 8:24] += 2 + 1j
    h = 3 ** (torch.rand(32, 32, 2, dtype=torch.float64, generator=rng) - 0.5)
    h[..., 1] *= math.sqrt(3)
    b_parts = torch.view_as_real(b)

    def solve(step, iterations, apply):
        x = torch.zeros_like(b)
        for _ in range(iterations):
            parts = torch.view_as_real(x)
            x = apply(torch.view_as_complex(parts - step * h * (parts - b_parts)))
        return x

    # Reference: one step 1 / max h for every pixel and part, so prox alone is exact.
    common = 1 / h.max()
    one = torch.full(b.shape, common.item(), dtype=torch.float64)
    exact = make()
    reference = solve(common, 300, lambda z: exact.prox(z, one))

    t = 0.5 / h
    tested, averaged = make(), make()
    result = solve(t, 150, lambda z: tested.proxParts(z, t))
    wrong = solve(t, 150, lambda z: averaged.prox(z, t.mean(-1)))
    size = reference.norm()
    assert (result - reference).norm() < limit * size
    assert (wrong - reference).norm() > limit * size  # Re and Im must stay apart


@pytest.mark.parametrize("decades, limit", [(0, 6e-4), (1, 2e-3), (2, 1e-2)])
def test_tv_prox_with_uneven_steps(decades, limit):
    # Smooth step map over `decades` decades; error over the distance moved.
    rng = torch.Generator().manual_seed(0)
    size = 192
    row, col = torch.meshgrid(torch.arange(size), torch.arange(size), indexing="ij")
    noise = torch.randn(size, size, 2, dtype=torch.float64, generator=rng)
    z = torch.exp(1j * ((row // 24 + col // 24) % 2).double())
    z = z + 0.15 * torch.view_as_complex(noise)
    coarse = torch.randn(1, 1, size + 16, size + 16, dtype=torch.float64, generator=rng)
    smooth = torch.nn.functional.avg_pool2d(coarse, 17, 1)[0, 0]
    smooth = (smooth - smooth.min()) / (smooth.max() - smooth.min())
    step = 0.05 * 10 ** (decades * (smooth - 0.5)) * (size - 1) ** 2
    reference = TV(1.0, iterations=1500).prox(z, step)
    error = (TV(1.0).prox(z, step) - reference).norm()
    assert error < 1.5 * limit * (reference - z).norm()


def test_tv_prox_without_a_step_moves_nothing():
    z = torch.randn(9, 9, dtype=torch.complex64)
    step = torch.zeros(9, 9)
    torch.testing.assert_close(TV(1.0).prox(z, step), z)
    step[:4] = 50.0  # some pixels only
    x = TV(1.0).prox(z, step)
    assert torch.isfinite(torch.view_as_real(x)).all()
    torch.testing.assert_close(x[4:], z[4:])


def _scan(side=6, pitch=3, photons=1e5, size=16):
    """Noisy scan of a blocky object, probe known, ~70 % overlap; starts at the truth."""
    data = ExperimentalData(operationMode="CPM")
    data.wavelength, data.zo, data.dxd = 632.8e-9, 0.05, 75e-6
    data.spectralDensity = data.theta = None
    dx = data.wavelength * data.zo / (size * data.dxd)
    grid = np.arange(side) * pitch
    data.encoder = np.array([(a, b) for a in grid for b in grid]) * dx
    data.ptychogram = np.ones((side**2, size, size), dtype=np.float32)
    data.entrancePupilDiameter = 10 * dx
    data._setData()
    params = Params()
    params.positionOrder = "sequential"
    r = Reconstruction(data, params)
    r.npsm = r.nosm = r.nlambda = r.nslice = 1
    r.initialObject, r.initialProbe = "ones", "circ"
    r.initializeObjectProbe()
    row, col = np.mgrid[: r.No, : r.No]
    blocks = (row // 7 + col // 7) % 2
    truth = (0.6 + 0.4 * blocks) * np.exp(0.8j * blocks)
    y, x = np.mgrid[:size, :size] - size // 2
    probe = np.exp(-(x**2 + y**2) / 18 + 0.05j * (x**2 + y**2))
    probe *= np.sqrt(photons / (np.abs(probe) ** 2).sum())
    rng = np.random.default_rng(0)
    for index, (a, b) in enumerate(r.positions):
        wave = fft2c(truth[a : a + size, b : b + size] * probe)
        data.ptychogram[index] = rng.poisson(np.abs(wave) ** 2)
    data._setData()
    r.object = truth.reshape(r.object.shape).astype(np.complex64)
    r.probe = probe.reshape(r.probe.shape).astype(np.complex64)
    engine = GradientEngine(r, data, params, DummyMonitor())
    engine.device = "cpu"
    return engine


def test_adam_and_preconditioned_reach_the_same_objective():
    reference = _scan()
    reference.lossFunction = poisson_loss
    reference.regularizers = [TV(weight=0.02)]
    adam = deepcopy(reference)
    reference.optimizerType = "preconditioned"
    reference.parameters = {"object": {"lr": 0.45}}
    # The default 0.1 slows the dark rim of the object: after 600 iterations the
    # objective would still be 2e-3 of its decrease above the minimum.
    reference.preconditionerAlpha = 0.01
    reference.numIterations = 600
    reference.reconstruct()
    adam.reconstruct(
        phases=[
            Phase(n, {"object": {"lr": rate}})
            for n, rate in ((200, 0.01), (200, 0.003), (200, 0.001))
        ]
    )
    ends = [run.reconstruction.error[-1] for run in (reference, adam)]
    decrease = reference.reconstruction.error[0] - min(ends)
    assert decrease > 0
    assert abs(ends[0] - ends[1]) < 1e-3 * decrease


class Recorder(UnitDisk):
    """Records the step shape and the order of the calls."""

    def __init__(self):
        super().__init__()
        self.calls = []

    def prepare(self, engine):
        assert engine.totalPower > 0
        self.calls.append("prepare")

    def prox(self, value, step):
        self.calls.append("prox")
        return super().prox(value, step)

    def proxParts(self, value, step):
        self.calls.append("proxParts")
        return value


def test_engine_regularizers_run_in_both_phases_of_the_recipe(proximal):
    recorder = Recorder()
    proximal.regularizers = [Smoothness(1e-4), recorder]
    phases = blind_recipe(10)
    proximal.reconstruct(phases=phases)
    # preconditioned: one step per pixel; Adam: one per real and imaginary part
    expected = ["prepare", "prox", "prox", "prepare"] + 8 * ["proxParts"]
    assert recorder.calls == expected

    recorder.calls.clear()
    phases[0].regularizers = []  # no prior in the start
    proximal.reconstruct(phases=phases)
    assert recorder.calls == ["prepare"] + 8 * ["proxParts"]


def test_any_object_can_be_prepared(proximal):
    class Penalty:
        weight = None

        def prepare(self, engine):
            self.weight = 1 / float(engine.totalPower)

        def __call__(self, model):
            return self.weight * model.object.abs().square().mean()

    penalty = Penalty()
    proximal.regularizers = [penalty]
    proximal.numIterations = 1
    proximal.reconstruct()
    assert penalty.weight == pytest.approx(1 / proximal.totalPower.item())


@pytest.mark.parametrize("optimizer", ["adam", "preconditioned"])
def test_update_per_batch_and_a_relaxed_probe(proximal, optimizer):
    proximal.optimizerType = optimizer
    proximal.parameters = {"object": {"lr": 0.05}, "probe": {"lr": 0.05}}
    probe_limit = UnitDisk(parameter="probe")
    proximal.regularizers = [TV(weight=0.01), probe_limit]
    proximal.updatePerBatch, proximal.batchSize = True, 2
    proximal.numIterations = 15
    proximal.reconstruct()
    proximal.relaxProbe()
    proximal.constraints = [OPRProjection(rank=2)]
    proximal.reconstruct()
    assert proximal.model.probe.field.shape[0] == 4  # one probe per frame
    # The rank projection runs last and can leave the disk a little.
    assert proximal.model.probe.field.abs().max() < 1.2
    assert proximal.reconstruction.error[-1] < proximal.reconstruction.error[0]


@pytest.mark.parametrize("relaxed", [False, True])
@pytest.mark.parametrize("centred", [False, True])
def test_divergence_is_named(proximal, centred, relaxed):
    proximal.optimizerType = "preconditioned"
    proximal.parameters = {"object": {"lr": 50.0}, "probe": {"lr": 40.0}}
    proximal.numIterations = 200
    if relaxed:
        proximal.relaxProbe()
        proximal.constraints = [OPRProjection(rank=2)]
    if centred:
        proximal.constraints = [ProbeCentering(), *proximal.constraints]
    with pytest.raises(
        FloatingPointError,
        match=r"diverged in iteration \d+ of 200.*'preconditioned' .*'object': 50, 'probe': 40",
    ):
        proximal.reconstruct()


def test_other_errors_are_not_called_divergence(proximal):
    def broken(engine, iteration):
        raise ValueError("a bug in a constraint")

    proximal.constraints = [broken]
    with pytest.raises(ValueError, match="a bug in a constraint"):
        proximal.reconstruct()


def _sum_of_terms(name, obj):
    """The penalty without its weight, as a sum: what priorWeight multiplies."""
    dy, dx = obj.diff(dim=-2), obj.diff(dim=-1)
    if name == "TV":
        squares = dy[..., :, :-1].abs() ** 2 + dx[..., :-1, :].abs() ** 2
        return squares.sqrt().sum()
    if name == "L1":
        return obj.abs().sum()
    return (dy.abs() ** 2).sum() + (dx.abs() ** 2).sum()


@pytest.mark.parametrize("photons", [1e3, 1e5])
@pytest.mark.parametrize("side", [3, 5])
@pytest.mark.parametrize("make", [TV, L1, Smoothness])
def test_one_priorWeight_means_the_same_at_every_dose_and_object_size(
    make, photons, side
):
    strength = 50.0
    engine = _scan(side=side, photons=photons)
    engine.lossFunction = poisson_loss
    engine.regularizers = [make(priorWeight=strength)]
    engine.prepareReconstruction()
    with torch.no_grad():
        predicted = engine.forward(torch.arange(side**2)).double()
        measured = engine.measuredIntensities.double()
        nll = (predicted - measured * predicted.log()).sum()
        penalty = _sum_of_terms(make.__name__, engine.model.object)
    objective = engine.runIteration(0) * engine.totalPower.item()  # kappa = 1
    # The penalty must be visible above the tolerance.
    assert strength * penalty > 1e-4 * abs(nll)
    assert objective == pytest.approx((nll + strength * penalty).item(), rel=1e-6)


def _weight_of_unit_priorWeight(loss, power):
    """The weight L1(priorWeight=1) gets for this loss, with 7 pixels."""
    penalty = L1(priorWeight=1.0)
    model = SimpleNamespace(object=torch.ones(7))
    penalty.prepare(SimpleNamespace(lossFunction=loss, totalPower=power, model=model))
    return penalty.weight


@pytest.mark.parametrize(
    "loss, kappa",
    [
        (amplitude_loss, 2.0),
        (partial(amplitude_loss, anscombe_offset_switch=True), 2.0),
        (partial(amplitude_loss, anscombe_offset_switch=True, gain=4.0), 0.5),
        (poisson_loss, 1.0),
        (partial(poisson_loss, gain=4.0, read_out_sigma=3.0), 1.0),
        (partial(mixed_poisson_gaussian_loss, gain=4.0, read_out_sigma=3.0), 1.0),
    ],
)
def test_kappa_gives_the_log_likelihood_curvature(loss, kappa):
    # At I = y the second derivative of the NLL in I is 1 / var(y), var = g I + s^2.
    options = getattr(loss, "keywords", {})
    gain, sigma = options.get("gain", 1.0), options.get("read_out_sigma", 0.0)
    y = torch.tensor(1e6, dtype=torch.float64)  # photons >> 1: Gaussian limit
    power = torch.tensor(123.0, dtype=torch.float64)
    curvature = torch.autograd.functional.hessian(lambda i: loss(i, y, power), y)
    assert _weight_of_unit_priorWeight(loss, power) == pytest.approx(
        7 / (kappa * 123.0)
    )
    assert (kappa * power * curvature).item() == pytest.approx(
        1 / (gain * y.item() + sigma**2), rel=1e-4
    )


def test_priorWeight_follows_the_loss_of_each_phase(proximal):
    weights = []

    class Recording(L1):
        def prepare(self, engine):
            super().prepare(engine)
            weights.append(self.weight)

    proximal.regularizers = [Recording(priorWeight=1.0)]
    losses = (amplitude_loss, poisson_loss)  # kappa 2, then 1
    proximal.reconstruct(phases=[Phase(1, lossFunction=loss) for loss in losses])
    assert weights[1] == pytest.approx(2 * weights[0])


def test_priorWeight_needs_a_loss_with_a_known_likelihood(proximal):
    proximal.lossFunction = intensity_loss
    proximal.regularizers = [TV(priorWeight=1.0)]
    with pytest.raises(ValueError, match="intensity_loss is not. Use weight"):
        proximal.reconstruct()


def test_a_regularizer_without_prox_is_applied_by_its_gradient(proximal):
    class Ridge(Regularizer):
        weight = 0.5

        def __init__(self):  # skipping the base constructor keeps its defaults
            pass

        def __call__(self, model):
            return self.weight * self.target(model).abs().square().mean()

    proximal.preconditionerAlpha = 0.25
    proximal.regularizers = [Ridge(), Smoothness(0.02)]  # smooth ones add up
    by_function = deepcopy(proximal)
    by_function.regularizers = [
        lambda model: 0.5 * model.object.abs().square().mean(),
        Smoothness(0.02),
    ]
    for run in (proximal, by_function):
        run.numIterations = 5
        run.reconstruct()
    np.testing.assert_array_equal(
        proximal.reconstruction.object, by_function.reconstruction.object
    )


@pytest.mark.parametrize("make", [L1, TV, Smoothness])
def test_a_penalty_on_a_fixed_parameter_changes_nothing(proximal, make):
    free = deepcopy(proximal)
    proximal.regularizers = [make(1.0, parameter="probe")]  # only the object is fitted
    for run in (proximal, free):
        run.numIterations = 3
        run.reconstruct()
    np.testing.assert_array_equal(
        proximal.reconstruction.object, free.reconstruction.object
    )


def test_deprecated_functions_keep_their_values():
    rng = torch.Generator().manual_seed(0)
    model = SimpleNamespace(object=torch.randn(1, 1, 1, 1, 9, 9, generator=rng) + 0j)
    with pytest.warns(DeprecationWarning, match=r"use Smoothness\(weight\)"):
        old = object_smoothness(model, weight=0.3)
    torch.testing.assert_close(Smoothness(0.3)(model), old)
    with pytest.warns(DeprecationWarning, match=r"use TV\(weight\)"):
        old = object_tv(model, weight=0.3, epsilon=0)
    torch.testing.assert_close(TV(0.3)(model), old)


def test_deprecation_points_at_the_line_that_runs_the_engine(proximal):
    # Python shows a DeprecationWarning only for the user's own script.
    proximal.regularizers = [partial(object_tv, weight=1e-3)]
    proximal.numIterations = 1
    with pytest.warns(DeprecationWarning, match="object_tv") as caught:
        proximal.reconstruct()
    assert {w.filename for w in caught if "object_tv" in str(w.message)} == {__file__}
