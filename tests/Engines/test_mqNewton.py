import numpy as np

import PtyLab
from PtyLab import Engines


def test_mqNewton_standard_momentum_reconstructs():
    _, reconstruction, _, _, engine = PtyLab.easyInitialize(
        "example:simulation_cpm", engine=Engines.mqNewton, dummyMonitor=True
    )
    engine.momentum_method = "momentum"
    engine.numIterations = 1

    engine.reconstruct()

    assert np.isfinite(reconstruction.object).all()
    assert np.isfinite(reconstruction.probe).all()
