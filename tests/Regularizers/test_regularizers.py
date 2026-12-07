import pytest
import numpy as np
from numpy.testing import assert_allclose
from PtyLab.Regularizers import TV, grad_TV, metric_at


@pytest.fixture
def complex_object():
    shape = (1, 1, 1, 1, 380, 380)
    obj = np.random.rand(*shape) + 1j * np.random.rand(*shape)
    return obj - (0.5 + 0.5j)


def test_grad_tv_matches_divergence(complex_object):
    epsilon = 1e-2
    gradient = np.gradient(complex_object, axis=(4, 5))
    norm = abs(gradient[0]) ** 2 + abs(gradient[1]) ** 2
    temp = [gradient[0] / np.sqrt(norm + epsilon), gradient[1] / np.sqrt(norm + epsilon)]
    TV_update = np.gradient(temp[0], axis=4) + np.gradient(temp[1], axis=5)
    TV_update_2 = grad_TV(complex_object, epsilon)
    assert_allclose(TV_update, TV_update_2)


def test_grad_tv_follows_global_phase_and_mirroring(complex_object):
    expected = grad_TV(complex_object)

    # The global phase of a ptychographic object is arbitrary.
    assert_allclose(grad_TV(1j * complex_object), 1j * expected)
    # Both gradient directions must be treated alike, whatever their sign.
    assert_allclose(grad_TV(complex_object[..., ::-1]), expected[..., ::-1])


def test_tv_matches_reference(complex_object):
    aleph = 1e-3

    # pad the last two axes with wrap-around so every pixel has 4 neighbours
    pad = [(0, 0)] * (complex_object.ndim - 2) + [(1, 1), (1, 1)]
    p = np.pad(complex_object, pad, mode="wrap")
    grad_x = p[..., 1:-1, 2:] - p[..., 1:-1, :-2]  # right - left
    grad_y = p[..., 2:, 1:-1] - p[..., :-2, 1:-1]  # below - above
    expected = np.sum(np.sqrt(abs(grad_x) ** 2 + abs(grad_y) ** 2 + aleph))

    assert_allclose(TV(complex_object, aleph), expected)


def test_metric_at_accepts_callable_metric():
    rng = np.random.default_rng(0)
    obj = rng.random((64, 64)) + 1j * rng.random((64, 64))
    args = (obj, np.linspace(-1e-5, 1e-5, 3), 1e-6, 500e-9)

    # Before the fix, a callable metric (incl. the default, TV) raised AttributeError.
    assert_allclose(metric_at(*args, metric=TV), metric_at(*args, metric="TV"))
    assert_allclose(metric_at(*args), metric_at(*args, metric="TV"))
