r"""
Optional penalties on a `PtychographyModel` state.

`TV`, `L1` and `Smoothness` are `Regularizer` objects. Each one decides how it
is applied, the optimizer only sets the step size:

- With a `prox` method (`TV`, `L1`, denoisers, hard limits): by a proximal step
  after the optimizer step.
- Without (`Smoothness`, or any plain function of the model): its gradient is
  added to that of the loss.

Both work with every `engine.optimizerType`.
"""

import math
import sys
import warnings
from numbers import Integral, Real
from operator import attrgetter

import torch

from .models import _PARAMETER_NAMES


def _has_prox(penalty):
    """Return whether `penalty` is applied by a proximal step, not by its gradient."""
    return (
        isinstance(penalty, Regularizer) and type(penalty).prox is not Regularizer.prox
    )


def _tv(image, weight, epsilon):
    """Return the weighted mean TV of a tensor with the two image axes last."""
    # Forward differences, cropped to the common (N - 1, N - 1) grid so that
    # dy and dx belong to the same pixel.
    dy = image[..., 1:, :-1] - image[..., :-1, :-1]
    dx = image[..., :-1, 1:] - image[..., :-1, :-1]
    return weight * (dy.abs().square() + dx.abs().square() + epsilon).sqrt().mean()


def _smoothness(image, weight):
    """Return the weighted mean squared differences, image axes last."""
    dy = image[..., 1:, :] - image[..., :-1, :]
    dx = image[..., :, 1:] - image[..., :, :-1]
    return weight * (dy.abs().square().mean() + dx.abs().square().mean())


class Regularizer:
    r"""
    Base class of the penalties in `engine.regularizers`.

    The engine minimizes the loss $f$ plus a penalty $R$ on a parameter $x$
    (the object, by default):

    $$
    \min_x\; f(x) + R(x).
    $$

    A subclass implements `__call__(model)`, the value of $R$. If $R$ is smooth
    that is all: its gradient is added to that of $f$.

    Some penalties have kinks, such as $|O|$ at $O = 0$, where they have no
    gradient. Their subclass also implements `prox(value, step)`. Then the
    optimizer steps on $f$ alone, to $z$, and the proximal step finds the point
    closest to $z$ that also keeps $R$ small:

    $$
    x \leftarrow \arg\min_u\; R(u) + \sum_{\mathbf{r}} \frac{|u_{\mathbf{r}} - z_{\mathbf{r}}|^2}{2\,t_{\mathbf{r}}},
    $$

    where $t_{\mathbf{r}}$ is the optimizer's step size at pixel $\mathbf{r}$
    (see `GradientEngine.stepSize`). One parameter takes one regularizer with a
    `prox`, and any number without.

    Args:
        weight (float, optional):
            Strength $w$ of the penalty, relative to the loss $f$: higher means
            a stronger preference. A good value depends on the data and the
            loss, so try a few that differ by factors of 10. Defaults to 1e-4.

        parameter (str, optional):
            Penalized parameter, by its name in `engine.parameters`. For
            `"probe"`, $R$ is a function of the scale-free field $F = P/s$, not
            of the physical probe. Nothing is penalized while the parameter is
            fixed. Defaults to `"object"`.

    Attributes:
        passes (int):
            Calls of `prox` in one `proxParts`. Defaults to 5.

    Raises:
        ValueError:
            If `weight` is not a nonnegative finite number.

    Examples:
        ```python
        from PtyLab.Engines.GradientEngine import Regularizer


        class NonNegativeObject(Regularizer):
            # Hard limit: a real, nonnegative object. R is 0 on the allowed
            # set, so its prox is the projection onto the set.

            def __call__(self, model):
                return 0.0

            def prox(self, value, step):
                return value.real.clamp(min=0).to(value.dtype)


        engine.regularizers = [NonNegativeObject()]
        ```
    """

    # Class-level defaults, so a subclass may skip this constructor.
    weight = 1e-4
    parameter = "object"
    passes = 5

    def __init__(self, weight=None, *, parameter=None):
        if weight is not None:  # else the default of the class
            if (
                isinstance(weight, bool)
                or not isinstance(weight, Real)
                or not 0 <= weight < math.inf
            ):
                raise ValueError("weight must be a nonnegative finite number.")
            self.weight = float(weight)
        if parameter is not None:
            self.parameter = parameter

    def __call__(self, model):
        r"""
        Return the value of the penalty.

        Args:
            model (PtychographyModel):
                Model that holds the penalized parameter.

        Returns:
            torch.Tensor or float:
                Real scalar $R$. With a `prox` it is only reported, so it may be
                0.0 for a hard limit, or for a denoiser whose penalty has no
                known value.
        """
        raise NotImplementedError

    def target(self, model):
        """
        Return the tensor of `model` that this penalty acts on, chosen by `parameter`.

        `"object"` gives `model.object` and `"probe"` the scale-free field
        `model.probe.field`. Use it in `__call__` instead of `model.object`, so
        that the penalty also works on other parameters.

        Args:
            model (PtychographyModel):
                Model that holds the penalized parameter.

        Returns:
            torch.nn.Parameter:
                The tensor that `parameter` names.
        """
        return attrgetter(_PARAMETER_NAMES.get(self.parameter, self.parameter))(model)

    def prox(self, value, step):
        r"""
        Return $\arg\min_x R(x) + \sum |x - z|^2 / (2t)$.

        Leave it out for a smooth penalty. It runs under `torch.no_grad`.

        Args:
            value (torch.Tensor):
                Parameter $z$ after the gradient step, for example the complex
                object of shape `(nlambda, nosm, 1, nslice, No, No)`.

            step (torch.Tensor):
                Positive step size $t$ of every pixel, with the shape of
                `value`.

        Returns:
            torch.Tensor:
                The minimizer, with the shape of `value`.
        """
        raise NotImplementedError

    def proxParts(self, value, step):
        r"""
        Return the proximal step when real and imaginary part have own step sizes.

        PyTorch's Adam steps a complex parameter like its `torch.view_as_real`
        form: real and imaginary part are two real numbers, each with its own
        step size. The sum to minimize is then
        $R(x) + \sum_k |x_k - z_k|^2 / (2 t_k)$ with $k \in \lbrace
        \mathrm{Re}, \mathrm{Im} \rbrace$ in every pixel. PyTorch has no
        proximal step, so it is solved here with `prox` alone, by repeating,
        from $x = z$ and with
        $s = \min(t_\mathrm{Re}, t_\mathrm{Im})$,

        $$
        x_k \leftarrow \mathrm{prox}(y,\, s)_k, \qquad
        y_k = x_k - \frac{s}{t_k}\,(x_k - z_k) .
        $$

        This is proximal gradient descent on that sum, with FISTA momentum on
        $x$. It is stable because $1/t_k \leq 1/s$, and one pass is exact where
        $t_\mathrm{Re} = t_\mathrm{Im}$. The default of 5 `passes` is meant for
        ratios of the two steps up to about 3, which is typical of Adam.
        Override it if you know a better way, for example for a denoiser, for
        which every pass is a network call.

        Args:
            value (torch.Tensor):
                Complex parameter $z$ after the gradient step.

            step (torch.Tensor):
                Positive step sizes, shape `(*value.shape, 2)`, real part first.

        Returns:
            torch.Tensor:
                The approximate minimizer, with the shape of `value`.
        """
        shared = step.amin(-1)  # s, one step per pixel
        ratio = shared[..., None] / step  # s / t_k, at most 1
        z = torch.view_as_real(value)
        x = y = z  # y: extrapolated x
        momentum = 1.0
        for _ in range(self.passes):
            moved = torch.view_as_complex(y - ratio * (y - z))
            new = torch.view_as_real(self.prox(moved, shared))
            following = (1 + math.sqrt(1 + 4 * momentum**2)) / 2
            y = new + (momentum - 1) / following * (new - x)
            x, momentum = new, following
        return torch.view_as_complex(x)

    def prepare(self, engine):
        """
        Get what the penalty needs from the engine; called before every run and phase.

        The data, `engine.totalPower` and the model are ready then, the
        optimizer is not. Does nothing unless a subclass overrides it.

        Args:
            engine (GradientEngine):
                Engine that is about to run.
        """


class Smoothness(Regularizer):
    r"""
    Penalize squared differences between neighbouring object pixels.

    $$
    R(O) = w\left(\left\langle |O_{y+1,x} - O_{y,x}|^2 \right\rangle + \left\langle |O_{y,x+1} - O_{y,x}|^2 \right\rangle\right)
    $$

    where $\langle\cdot\rangle$ is the mean over all pixel pairs (and modes) of
    the complex object $O$. This quadratic penalty (L2 on the object gradient)
    suppresses strong gradients and smooths a noisy reconstruction, edges
    included. `TV` keeps edges sharper.

    Args:
        weight, parameter:
            See `Regularizer`.

    Examples:
        ```python
        from PtyLab.Engines.GradientEngine import Smoothness

        engine.regularizers = [Smoothness(weight=1e-4)]
        ```
    """

    def __call__(self, model):
        return _smoothness(self.target(model), self.weight)


class L1(Regularizer):
    r"""
    Penalize the modulus (L1) of the object, which sets weak pixels exactly to zero.

    The penalty is the mean modulus of the object,

    $$
    R(O) = w\,\langle |O| \rangle = \frac{w}{N} \sum_{\mathbf{r}} |O_{\mathbf{r}}|,
    $$

    where $N$ is the number of object pixels (and states). It suits sparse
    objects, which are zero almost everywhere.

    Its proximal step (see `Regularizer`) has a simple answer: every
    pixel of the gradient step's result $z$ keeps its phase, and its modulus
    shrinks by $\tau_{\mathbf{r}} = w\,t_{\mathbf{r}}/N$, stopping at zero
    (soft threshold):

    $$
    O_{\mathbf{r}} = \max\left(|z_{\mathbf{r}}| - \tau_{\mathbf{r}},\, 0\right) \frac{z_{\mathbf{r}}}{|z_{\mathbf{r}}|} .
    $$

    Pixels weaker than $\tau_{\mathbf{r}}$ become exactly zero.

    Args:
        weight, parameter:
            See `Regularizer`.

    Examples:
        ```python
        from PtyLab.Engines.GradientEngine import L1

        engine.regularizers = [L1(weight=1e-2)]
        ```
    """

    def __call__(self, model):
        return self.weight * self.target(model).abs().mean()

    def prox(self, value, step):
        threshold = self.weight * step / value.numel()
        # A zero pixel stays zero: the clamp only avoids 0 / 0.
        modulus = value.abs().clamp_min(torch.finfo(step.dtype).tiny)
        return value * (1 - threshold / modulus).clamp_min(0)


class TV(Regularizer):
    r"""
    Penalize the exact isotropic total variation (TV) of the object.

    The penalty is the mean size of the jumps between neighbouring pixels,

    $$
    R(O) = \frac{w}{N} \sum_{y,x} \sqrt{|O_{y+1,x} - O_{y,x}|^2 + |O_{y,x+1} - O_{y,x}|^2},
    $$

    where $N$ is the number of pixels in the sum. It removes noise but keeps
    sharp edges: noisy areas turn into flat patches.

    Its proximal step (see `Regularizer`) finds the object closest to
    the gradient step's result $z$ that has small jumps:

    $$
    O \leftarrow \arg\min_u\; R(u) + \sum_{\mathbf{r}} \frac{|u_{\mathbf{r}} - z_{\mathbf{r}}|^2}{2\,t_{\mathbf{r}}} .
    $$

    Unlike in `L1`, the jumps tie neighbouring pixels together, so there
    is no closed form. A few inner iterations solve it, each proximal step
    starting from the solution of the previous one.

    Args:
        weight, parameter:
            See `Regularizer`.

        iterations (int, optional):
            Inner iterations per proximal step. Raise it if the reported loss
            goes up, which can happen with a strong penalty. Defaults to 20.

    Raises:
        ValueError:
            If `iterations` is not a positive integer, or as in `Regularizer`.

    Notes:
        The inner iterations are accelerated projected gradient steps on the
        dual problem (Beck and Teboulle, 2009), with a rate per pixel set from
        the step sizes around it.

    Examples:
        ```python
        from PtyLab.Engines.GradientEngine import TV

        engine.regularizers = [TV(weight=0.1)]
        ```
    """

    def __init__(self, weight=None, iterations=20, *, parameter=None):
        super().__init__(weight, parameter=parameter)
        if (
            isinstance(iterations, bool)
            or not isinstance(iterations, Integral)
            or iterations < 1
        ):
            raise ValueError("iterations must be a positive integer.")
        self.iterations = iterations
        self._dual = None  # p of the previous call, (2, ..., No - 1, No - 1)

    def __call__(self, model):
        return _tv(self.target(model), self.weight, epsilon=0)

    @staticmethod
    def _differences(x):
        """Return $Dx$: `(dy, dx)` on the `(N - 1, N - 1)` grid of `_tv`."""
        corner = x[..., :-1, :-1]
        return torch.stack((x[..., 1:, :-1] - corner, x[..., :-1, 1:] - corner))

    @staticmethod
    def _adjoint(p):
        """Return $D^T p$ on the `(N, N)` object grid."""
        p_y, p_x = p
        out = p.new_zeros(*p_y.shape[:-2], p_y.shape[-2] + 1, p_y.shape[-1] + 1)
        out[..., :-1, :-1] -= p_y + p_x
        out[..., 1:, :-1] += p_y
        out[..., :-1, 1:] += p_x
        return out

    def prox(self, value, step):
        if self.weight == 0:
            return value
        # tau = w t / N: the smoothing strength of every pixel, with the N terms of
        # the mean in _tv (the last row and column have no jump).
        tau = self.weight * step / value[..., 1:, 1:].numel()
        # Dual step per pixel. Row (y, x) of D diag(tau) D^T sums in modulus to at
        # most 4 tau(y, x) + 4 tau(neighbour), which bounds the curvature there.
        # Both differences share the rate, so projecting onto |p| <= 1 stays exact.
        # The floor avoids 1 / 0; so small a tau moves nothing anyway.
        neighbour = torch.maximum(tau[..., 1:, :-1], tau[..., :-1, 1:])
        rate = 1 / (4 * (tau[..., :-1, :-1] + neighbour)).clamp_min(1e-15)

        p = self._dual
        shape = (2, *value[..., 1:, 1:].shape)
        if (
            p is None
            or p.shape != shape
            or p.dtype != value.dtype
            or p.device != value.device
        ):
            p = value.new_zeros(shape)
        q, momentum = p, 1.0  # q: extrapolated dual
        for _ in range(self.iterations):
            new = q + rate * self._differences(value - tau * self._adjoint(q))
            # Project every pixel's (p_y, p_x) onto the unit ball.
            new = new / new.abs().square().sum(0).sqrt().clamp_min(1)
            following = (1 + math.sqrt(1 + 4 * momentum**2)) / 2
            q = new + (momentum - 1) / following * (new - p)
            p, momentum = new, following
        self._dual = p
        return value - tau * self._adjoint(p)


def _warn_deprecated(message):
    """Warn at the user's own line; deeper ones Python hides by default."""
    # The engine calls a penalty from several frames below engine.reconstruct().
    level, frame = 2, sys._getframe(1)
    while frame.f_back is not None and frame.f_globals.get("__name__", "").startswith(
        "PtyLab."
    ):
        level, frame = level + 1, frame.f_back
    warnings.warn(message, DeprecationWarning, stacklevel=level)


def object_smoothness(model, weight=1e-4):
    """
    Deprecated: use `Smoothness(weight)`, which gives the same results.

    Args:
        model (PtychographyModel):
            Model whose `object` is penalized.

        weight (float, optional):
            Weight of the penalty. Defaults to 1e-4.

    Returns:
        torch.Tensor:
            Real scalar penalty.
    """
    _warn_deprecated("object_smoothness is deprecated; use Smoothness(weight).")
    return _smoothness(model.object, weight)


def object_tv(model, weight=1e-4, epsilon=1e-6):
    r"""
    Deprecated: use `TV(weight)`, with the same meaning of `weight`.

    `TV` is the exact total variation. This function rounds it off to have a
    gradient everywhere, so results differ slightly:

    $$
    R(O) = w\left\langle \sqrt{|O_{y+1,x} - O_{y,x}|^2 + |O_{y,x+1} - O_{y,x}|^2 + \epsilon} \right\rangle
    $$

    Args:
        model (PtychographyModel):
            Model whose `object` is penalized.

        weight (float, optional):
            Weight $w$ of the penalty. Defaults to 1e-4.

        epsilon (float, optional):
            Offset $\epsilon$ under the square root, in squared object units.
            Differences much smaller than $\sqrt{\epsilon}$ are penalized
            quadratically. Defaults to 1e-6.

    Returns:
        torch.Tensor:
            Real scalar penalty.
    """
    _warn_deprecated(
        "object_tv is deprecated; use TV(weight). TV is exact instead of rounded "
        "off by epsilon, so results differ slightly."
    )
    return _tv(model.object, weight, epsilon)
