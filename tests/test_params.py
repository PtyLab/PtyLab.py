import warnings

import pytest

import PtyLab
from PtyLab import Engines, Params

DEPRECATED = ["OPRP", "SHG_probe", "adaptiveMomentumAcceleration", "TV_autofocus_aleph"]


def test_creating_params_does_not_warn():
    with warnings.catch_warnings():
        warnings.simplefilter("error", DeprecationWarning)
        Params()


@pytest.mark.parametrize("name", DEPRECATED)
def test_deprecated_settings_warn_but_still_work(name):
    params = Params()
    # Old scripts set these; they must keep running, with a warning.
    with pytest.warns(DeprecationWarning, match=f"params.{name}"):
        setattr(params, name, True)
    with pytest.warns(DeprecationWarning):
        assert getattr(params, name) is True


@pytest.mark.parametrize("name", ["purityZScanPlot", "purityWavelengthScanPlot"])
def test_unused_purity_plot_switches_are_deprecated(name):
    with pytest.warns(DeprecationWarning, match="no effect"):
        setattr(Params(), name, False)


def test_purity_settings_moved_to_engine():
    from PtyLab.Engines.purityPIE import PURITY_DEFAULTS

    experimentalData, reconstruction, params, monitor, _ = PtyLab.easyInitialize(
        "example:simulation_cpm", operationMode="CPM", dummyMonitor=True
    )
    params.gpuSwitch = False
    # old scripts set them on params: they warn, and the engine picks them up
    with pytest.warns(DeprecationWarning, match="engine.purityZScanRange"):
        params.purityZScanRange = 5e-6
    with pytest.warns(DeprecationWarning, match="0.5.0"):
        assert params.purityZScanRange == 5e-6
    with pytest.warns(DeprecationWarning):
        assert params.purityAdaptive == PURITY_DEFAULTS["purityAdaptive"]

    with warnings.catch_warnings():
        warnings.simplefilter("error", DeprecationWarning)
        engine = Engines.purityPIE(reconstruction, experimentalData, params, monitor)
    assert engine.purityZScanRange == 5e-6
    assert engine.purityAdaptive is True
