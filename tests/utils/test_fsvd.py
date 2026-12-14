"""Randomized SVD (PtyLab.utils.fsvd), used by OPR with OPR_tsvd_type="randomized"."""

import numpy as np
import pytest

from PtyLab.utils.fsvd import rsvd
from PtyLab.utils.gpuUtils import asNumpyArray

try:
    import cupy as cp

    HAS_GPU = cp.cuda.is_available()
except Exception:
    cp = None
    HAS_GPU = False

RANK = 5
devices = pytest.mark.parametrize(
    "gpu",
    [
        False,
        pytest.param(
            True, marks=pytest.mark.skipif(not HAS_GPU, reason="no CUDA GPU available")
        ),
    ],
)


def probe_stack_matrix(m=4096, n=200):
    """A matrix like a measured OPR probe stack, and its exact rank-5 truncation.

    Five decaying components and a flat noise tail 0.5 % of the strongest, as in the
    stacks of the OPR example. Built from its SVD, so the truncation is known.
    """
    rng = np.random.default_rng(1)

    def orthonormal(rows, columns):
        real, imag = rng.normal(size=(2, rows, columns))
        return np.linalg.qr(real + 1j * imag)[0]

    s = np.full(n, 0.005)
    s[:RANK] = [1.0, 0.4, 0.2, 0.1, 0.05]
    U, Vh = orthonormal(m, n), orthonormal(n, n)
    A = (U * s) @ Vh
    return A.astype(np.complex64), (U[:, :RANK] * s[:RANK]) @ Vh[:RANK]


def low_rank(A, gpu, **kwargs):
    if gpu:
        assert cp is not None  # the GPU case is skipped without CuPy
        A = cp.asarray(A)
    U, s, Vh = rsvd(A, RANK, **kwargs)
    return asNumpyArray((U * s) @ Vh)


@devices
def test_rsvd_is_repeatable_and_leaves_the_global_random_state_alone(gpu):
    A, _ = probe_stack_matrix()
    np.random.seed(3)
    expected_draw = np.random.rand()

    np.random.seed(3)
    first = low_rank(A, gpu)
    assert np.random.rand() == expected_draw
    np.testing.assert_array_equal(low_rank(A, gpu), first)


@devices
def test_rsvd_matches_the_exact_truncation(gpu):
    A, exact = probe_stack_matrix()
    for seed in range(3):
        error = np.linalg.norm(low_rank(A, gpu, seed=seed) - exact)
        assert error / np.linalg.norm(exact) < 1e-4


def test_rsvd_clamps_rank_to_available_columns():
    A = probe_stack_matrix()[0][:, :3]
    U, s, Vh = rsvd(A, RANK)
    assert U.shape[1] == len(s) == len(Vh) == 3
    np.testing.assert_allclose((U * s) @ Vh, A, atol=1e-6)
