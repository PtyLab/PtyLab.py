from collections.abc import Callable

import numpy as np

from PtyLab.Operators.Operators import aspw
from PtyLab.utils.gpuUtils import asNumpyArray, getArrayModule, isGpuArray
from PtyLab.utils.utils import fft2c


def std(field, aleph=1e-2):
    """
    Return the standard deviation of a field.

    Parameters
    ----------
    field: np.ndarray
    aleph: float
        Ignored

    Returns
    -------
    standard deviation of field as implemented in numpy

    """
    xp = getArrayModule(field)
    return asNumpyArray(xp.std(field))


def min_std(*args, **kwargs):
    """
    Return minus the standard deviation of a field.

    See ``PtyLab.Regularizers.std`` for more info.

    Parameters
    ----------
    field: np.ndarray
        field
    aleph: float
        Ignored

    Returns
    -------

    minus the standard deviation of the field

    """
    return -std(*args, **kwargs)


def TV(field, aleph=1e-3):
    """
    Calculate Total Variation of a field.

    Parameters
    ----------
    field: np.ndarray
        Optical field to process
    aleph: float
        Tiny constant to avoid dividing by zero

    Returns
    -------
    TV_value: float
        Total variation of the field.
    """

    xp = getArrayModule(field)

    grad_x = xp.roll(field, -1, axis=-1) - xp.roll(field, 1, axis=-1)
    grad_y = xp.roll(field, -1, axis=-2) - xp.roll(field, 1, axis=-2)
    value = xp.sum(xp.sqrt(abs(grad_x) ** 2 + abs(grad_y) ** 2 + aleph))
    value = float(asNumpyArray(value))
    return value


def metric_at(
    object_estimate,
    dz,
    dx,
    wavelength,
    ss=(slice(None, None), slice(None, None)),
    intensity_only=False,
    return_propagated=False,
    average_by_power=True,
    metric: str | Callable = TV,
    savemem=True,
) -> tuple[np.ndarray, np.ndarray] | np.ndarray:
    """
    Return the value of a metric function over a range of distances given by dz.

    Note on savemem:
        When savemem == False, the entire field is propagated and only afterwards
        a slice is extracted. This is the right way to do it for larger
        propagation distances. However, for small propagation distances a lot of
        time can be saved by only propagating the sliced area in the original,
        and for autofocusing typically only small amounts of propagation are
        required.

    Parameters
    ----------
    object_estimate: np.ndarray
        the field that has to be propagated
    dz: np.ndarray
        Distances to propagate to
    dx: float
        Pixel size of the field
    wavelength: float
        Wavelength to be propagated at
    ss: tuple[slice, slice]
        The region to propagate.
    intensity_only: bool
        Whether to only assess the intensity or the complex field
    return_propagated: bool
        If true, returns the propagated field
    average_by_power: bool
        Divide metric by the average intensity for every distance
    metric: Callable or str
        The quality metric to be employed. Should have signature
        function(x, eps) and return a single floating point number.
        Alternatively, one can provide 'TV', 'STD' or 'MIN_STD' as a metric and
        it will be mapped to the corresponding functions in this module.
    savemem:
        Save memory. Default true

    Returns
    -------

    """
    possible_metrics = {"TV": TV, "STD": std, "MIN_STD": min_std}
    if not callable(metric):
        try:
            metric = possible_metrics[metric.upper()]
        except KeyError:
            raise KeyError(
                f"Could not map {metric} to a metric. "
                f"Allowed keywords are: {list(possible_metrics)}"
            ) from None

    if savemem:
        # SY and sx are extracting after propagation, sy1 and sx1 are extracting before
        sy, sx = slice(None, None), slice(None, None)
        sy1, sx1 = ss
    else:
        sy, sx = ss
        sy1, sx1 = slice(None, None), slice(None, None)

    xp = getArrayModule(object_estimate)
    if isGpuArray(dz):
        dz = dz.get()

    OE_ff = fft2c(object_estimate[..., sy1, sx1])

    def op(x):
        return abs(x) ** 2 if intensity_only else x

    scores = []
    OEs = []
    for z in dz:
        OE = op(
            aspw(
                xp.squeeze(OE_ff),
                z=float(z),
                wavelength=float(wavelength),
                # width of the field actually propagated (the crop if savemem)
                L=dx * OE_ff.shape[-1],
                bandlimit=False,
                is_FT=True,
            )[0][sy, sx]
        )
        if average_by_power and not intensity_only:
            OE = OE / (abs(OE) ** 2).mean()
        elif average_by_power and intensity_only:
            OE = OE / OE.mean()

        score = metric(OE)
        OEs.append(asNumpyArray(OE))
        scores.append(score)
    if return_propagated:
        return np.array(scores), np.array(OEs)
    else:
        return np.array(scores)


def grad_TV(field, epsilon=1e-2):
    """
    Calculate the total-variation update of a field.

    Returns ``div(grad(field) / sqrt(|grad(field)|^2 + epsilon))`` over the last
    two axes, i.e. the negative gradient of the smoothed TV norm.

    Parameters
    ----------
    field: np.ndarray
        Field to regularize. The last two axes are taken as (y, x).
    epsilon: float
        Small constant that smooths the TV norm and avoids dividing by zero.

    Returns
    -------
    TV update with the same shape as ``field``.
    """
    xp = getArrayModule(field)
    gradient = xp.array(xp.gradient(field, axis=(-2, -1)))
    norm = xp.sqrt(xp.sum(abs(gradient) ** 2, axis=0) + epsilon)
    gradient /= norm
    # divergence of the normalized gradient: d/dy of the y-component + d/dx of x
    return xp.gradient(gradient[0], axis=-2) + xp.gradient(gradient[1], axis=-1)
