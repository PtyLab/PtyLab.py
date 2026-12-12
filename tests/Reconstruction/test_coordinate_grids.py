import numpy as np
import pytest

import PtyLab


@pytest.fixture
def reconstruction():
    _, reconstruction, *_ = PtyLab.easyInitialize(
        "example:simulation_cpm", operationMode="CPM", dummyMonitor=True
    )
    return reconstruction


def test_probe_grid_is_centred_like_fft2c(reconstruction):
    # Zero at pixel Np // 2 (where fft2c puts the zero frequency) and spacing
    # exactly dxp. The old linspace(-N/2, N/2, N) grid put zero half a pixel
    # off and stretched the spacing by N / (N - 1).
    N = reconstruction.Np
    x = reconstruction.xp
    assert x.shape == (N,)
    assert x[N // 2] == 0
    np.testing.assert_allclose(np.diff(x), reconstruction.dxp, rtol=1e-12)
    np.testing.assert_array_equal(reconstruction.Xp[0], x)
    np.testing.assert_array_equal(reconstruction.Yp[:, 0], x)


def test_object_and_detector_grids_are_centred(reconstruction):
    grids = [
        (reconstruction.xo, reconstruction.No, reconstruction.dxo),
        (reconstruction.xd, reconstruction.Nd, reconstruction.dxd),
        (reconstruction.data.xd, reconstruction.data.Nd, reconstruction.data.dxd),
    ]
    for x, n, d in grids:
        assert x[n // 2] == 0
        np.testing.assert_allclose(np.diff(x), d, rtol=1e-12)
