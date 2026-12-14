import warnings

import pytest

from PtyLab import Params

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


def test_purity_settings_on_params_raise():
    with pytest.raises(AttributeError, match="purityZScanRange.*purityPIE engine"):
        Params().purityZScanRange = 5e-6
