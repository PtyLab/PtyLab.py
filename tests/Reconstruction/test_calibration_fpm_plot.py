import time

import matplotlib.pyplot as plt
import numpy as np

from PtyLab.Reconstruction.CalibrationFPM import IlluminationCalibration


def test_calibration_plot_returns_on_a_static_backend():
    # With a canvas nobody can close (Agg, notebooks), plotCalibration used to
    # loop over the images forever, waiting for its figure to be closed.
    plt.switch_backend("agg")
    calib = object.__new__(IlluminationCalibration)  # only the plotting fields
    calib.searchGridSize, calib.img_size = 2, 16
    calib.apertRadiusPixel = calib.apertRadiusPixel_init = 4.0
    images = np.random.default_rng(0).random((5, 16, 16))
    positions = np.zeros((5, 2))

    start = time.perf_counter()
    calib.plotCalibration(images, positions, positions)
    assert time.perf_counter() - start < 10  # no plt.pause per image either
    assert plt.figure(3).axes[0].get_title() == "position calibration results, image 0"
    plt.close("all")
