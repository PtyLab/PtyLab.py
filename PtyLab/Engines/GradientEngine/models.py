"""
Torch components for the ptychographic forward model.
"""

import math
from typing import Any

import numpy as np
import torch

# Public parameter names -> model parameter names. The probe parameter is
# scale-free (probe.field = P / s); users select it as "probe". "positions"
# estimates the offsets from the start positions.
_PARAMETER_NAMES = {"probe": "probe.field", "positions": "position_offsets"}


class SharedProbe(torch.nn.Module):
    r"""
    Entrance probe shared by every scan frame, stored scale-free.

    The physical probe is

    $$
    P = s\,F,
    $$

    where the field $F$ (`field`) is the optimized parameter and the scale $s$
    (`scale`) a fixed real buffer, which `GradientEngine` sets from the
    measured photons per frame (see `probe_scale`). $F$ is then of order one
    at every photon count, so one Adam learning rate fits all data: Adam steps
    are about `lr` in the parameter's own units.

    Args:
        field (array_like):
            Physical probe of shape `(nlambda, 1, npsm, 1, Np, Np)`.

        scale (float, optional):
            Probe scale $s$, rounded to a power of two. Defaults to 1.0.

    Notes:
        $s$ is kept a power of two, so converting between $F$ and the physical
        probe is exact in floating point.

    Examples:
        ```python
        probe = engine.model.probe  # a SharedProbe after the first reconstruct()
        probe.scale  # power of two s, set from the photons per frame
        probe.physical_field()  # P = s F, differentiable
        probe.mode_powers()  # (nlambda, npsm)
        ```
    """

    scale: torch.Tensor  # registered buffer

    def __init__(self, field, scale=1.0):
        super().__init__()
        self.register_buffer("scale", torch.tensor(_power_of_two(scale)))
        self.field = torch.nn.Parameter(
            torch.as_tensor(field, dtype=torch.complex64) / self.scale
        )

    def physical_field(self):
        r"""
        Return the physical probe $P = sF$.

        Returns:
            torch.Tensor:
                Differentiable physical probe.
        """
        return self.scale * self.field

    def forward(self, indices):
        """
        Return one broadcast view of the six-axis physical probe per frame.

        Args:
            indices (torch.Tensor):
                Frame indices of the batch.

        Returns:
            torch.Tensor:
                Probe of shape `(batch, nlambda, 1, npsm, 1, Np, Np)`.
        """
        field = self.physical_field()
        return field.unsqueeze(0).expand(len(indices), *field.shape)

    def mode_powers(self):
        r"""
        Return the power of each probe mode.

        $$
        s_m = \sum_{\mathbf{r}} |P_m(\mathbf{r})|^2,
        $$

        in physical units, so $\sum_m s_m$ is the total probe power.

        Returns:
            torch.Tensor:
                Detached real powers of shape `(nlambda, npsm)`.
        """
        with torch.no_grad():
            power = squared_modulus(self.physical_field()).sum(dim=(-2, -1))
        # (nlambda, 1, npsm, 1) -> (nlambda, npsm)
        return power[:, 0, :, 0]

    def set_scale(self, scale):
        r"""
        Change the scale $s$ while keeping the physical probe unchanged.

        Args:
            scale (float):
                New scale, rounded to a power of two.
        """
        scale = _power_of_two(scale)
        with torch.no_grad():
            self.field.mul_(self.scale / scale)
            self.scale.fill_(scale)

    def reset_from_array(self, field):
        """
        Copy a physical probe into the existing parameter.

        Args:
            field (array_like):
                Physical probe with the shape of `field`.

        Raises:
            ValueError:
                If the shape differs from the parameter's.
        """
        value = torch.as_tensor(field, dtype=self.field.dtype, device=self.field.device)
        if value.shape != self.field.shape:
            raise ValueError(
                f"Probe shape changed from {tuple(self.field.shape)} to {tuple(value.shape)}."
            )
        with torch.no_grad():
            self.field.copy_(value / self.scale)


class OPRProbe(SharedProbe):
    r"""
    One entrance probe per scan frame, for orthogonal probe relaxation (OPR).

    Frame $j$ has its own probe $P_j = s\,F_j$, so pulse-to-pulse changes of
    the source (flux, pointing, wavefront) can be fitted. On its own a free
    probe per frame is far too flexible; `OPRProjection` keeps the stack in a
    low-dimensional subspace after each step,

    $$
    P_j(\mathbf{r}) \approx \sum_{k=1}^{K} c_{jk}\,B_k(\mathbf{r}),
    $$

    as the classic `OPR` engine does. Every probe mode varies between frames;
    the modes still add incoherently within a frame.

    The parameter keeps the name `"probe.field"` (selected as `"probe"`), so
    `parameters`, learning rates and phases work unchanged. Create it from a shared probe with
    `from_probe` or `GradientEngine.relaxProbe`.

    Args:
        field (array_like):
            Physical probe stack of shape
            `(frames, nlambda, 1, npsm, 1, Np, Np)`.

        scale (float, optional):
            Probe scale $s$, rounded to a power of two. Defaults to 1.0.

    Examples:
        ```python
        engine.relaxProbe()  # engine.model.probe becomes an OPRProbe
        engine.reconstruct()
        engine.model.probe.frame_powers()  # (frames, nlambda, npsm)
        ```
    """

    @classmethod
    def from_probe(cls, probe, frames):
        """
        Start every frame from the same shared probe.

        Args:
            probe (SharedProbe):
                Shared probe; its scale is kept.

            frames (int):
                Number of scan frames.

        Returns:
            OPRProbe:
                Stack on the device of `probe`.
        """
        field = probe.physical_field().detach()
        stack = cls(field.expand(frames, *field.shape).clone(), probe.scale.item())
        return stack.to(field.device)

    def forward(self, indices):
        """
        Return the physical probes of the frames of a batch.

        Args:
            indices (torch.Tensor):
                Frame indices of the batch.

        Returns:
            torch.Tensor:
                Probes of shape `(batch, nlambda, 1, npsm, 1, Np, Np)`.
        """
        # Scale only the gathered frames, not the whole stack.
        return self.scale * self.field[indices]

    def frame_powers(self):
        r"""
        Return the power $\sum_{\mathbf{r}} |P_{jm}(\mathbf{r})|^2$ of every frame and mode.

        Returns:
            torch.Tensor:
                Detached real powers of shape `(frames, nlambda, npsm)`.
        """
        with torch.no_grad():
            power = squared_modulus(self.field).sum(dim=(-2, -1)) * self.scale**2
        # (frames, nlambda, 1, npsm, 1) -> (frames, nlambda, npsm)
        return power[:, :, 0, :, 0]

    def mode_powers(self):
        """
        Return the power of each probe mode, averaged over the frames.

        Returns:
            torch.Tensor:
                Detached real powers of shape `(nlambda, npsm)`.
        """
        return self.frame_powers().mean(dim=0)

    def shared_estimate(self):
        r"""
        Return one six-axis probe that best represents the stack.

        For each wavelength and mode, with the frames as rows of $A$
        ($A_{j\mathbf{r}} = P_j(\mathbf{r})$) and $v_1$ the leading
        eigenvector of $G = AA^\dagger$,

        $$
        \bar P = \frac{v_1^\dagger A}{\sqrt{J}},
        $$

        the dominant OPR component, with $\sum|\bar P|^2 = \lambda_1 / J$
        (the mean frame power when one component dominates). If all frames
        are equal, $\bar P$ is that probe. It is exported as
        `reconstruction.probe` for monitoring and as a start for a shared run.

        Returns:
            torch.Tensor:
                Detached probe of shape `(nlambda, 1, npsm, 1, Np, Np)`.
        """
        with torch.no_grad():
            field = self.field
            estimate = torch.empty_like(field[0])
            for wavelength in range(field.shape[1]):
                for mode in range(field.shape[3]):
                    rows = field[:, wavelength, 0, mode, 0].flatten(-2)  # (J, N)
                    _, V = frame_modes(rows)
                    v = V[:, 0]
                    # Eigenvector phase is free; pick it so the frames add in phase.
                    phase = torch.sgn(v.sum())
                    v = v * (phase.conj() if phase != 0 else 1)
                    estimate[wavelength, 0, mode, 0] = (v.conj() @ rows).view(
                        field.shape[-2:]
                    ) / math.sqrt(len(rows))
            return self.scale * estimate

    def reset_from_array(self, field):
        """
        Copy a physical probe stack, or one shared probe for every frame.

        Args:
            field (array_like):
                Stack with the shape of `field`, or a six-axis probe
                `(nlambda, 1, npsm, 1, Np, Np)` copied to all frames.
        """
        value = torch.as_tensor(field, dtype=self.field.dtype, device=self.field.device)
        if value.shape == self.field.shape[1:]:
            value = value.expand_as(self.field)
        super().reset_from_array(value)


def frame_modes(rows):
    r"""
    Return the eigenvalues and eigenvectors of the frame Gram matrix.

    With the frames as rows of $A$ (shape `(J, N)`), $G = AA^\dagger$ is only
    $J \times J$. Its eigenvectors $V$ give the SVD $A = V\Sigma U^\dagger$
    without forming the large $U$: $\lambda_k = \sigma_k^2$, and the best
    rank-$K$ approximation is $V_K V_K^\dagger A$.

    Args:
        rows (torch.Tensor):
            Complex matrix of shape `(J, N)`.

    Returns:
        tuple:
            `(eigenvalues, V)`: real `(J,)` in descending order and the
            eigenvectors as the columns of `(J, J)`, in the dtype of `rows`.
    """
    # Gram in the data precision, eigh in double: weak components lie many
    # orders of magnitude below the strongest.
    gram = (rows @ rows.conj().T).to(torch.complex128)
    eigenvalues, V = torch.linalg.eigh(gram)  # ascending
    return eigenvalues.flip(-1), V.flip(-1).to(rows.dtype)


def probe_scale(photons_per_frame, frame_pixels):
    r"""
    Return the probe scale for a mean frame power, rounded to a power of two.

    $$
    s = \sqrt{\frac{N_{\mathrm{frame}}}{N_{\mathrm{pix}}}}
    $$

    is the amplitude of a probe spreading the frame's $N_{\mathrm{frame}}$
    photons evenly over the $N_{\mathrm{pix}}$ pixels of the probe window. A
    unitary propagator conserves power, so $\sum |P|^2$ is about the photons
    per frame for a transmission near one, and $|F|^2$ then averages about one
    over the window.

    Args:
        photons_per_frame (float):
            Mean measured photons per frame $N_{\mathrm{frame}}$.

        frame_pixels (int):
            Number of pixels $N_{\mathrm{pix}}$ in the probe window.

    Returns:
        float:
            Probe scale $s$, rounded to a power of two.

    Raises:
        ValueError:
            If the scale is not positive and finite.

    Examples:
        ```python
        from PtyLab.Engines.GradientEngine.models import probe_scale

        probe_scale(1e6, 128**2)  # sqrt(1e6 / 128**2) = 7.8, rounded to 8.0
        ```
    """
    return _power_of_two((float(photons_per_frame) / frame_pixels) ** 0.5)


def squared_modulus(field):
    r"""
    Return $|u|^2$ computed as $\mathrm{Re}(u)^2 + \mathrm{Im}(u)^2$.

    Args:
        field (torch.Tensor):
            Complex field $u$.

    Returns:
        torch.Tensor:
            Real squared modulus with the shape of `field`.

    Notes:
        `field.abs().square()` takes a square root only to square it again. On
        the 512/128 CPM fixture this form makes a full-scan CUDA iteration
        about 30% faster, with the same values and gradients up to rounding.
    """
    return torch.view_as_real(field).square().sum(dim=-1)


def fourier_shift(field, shift):
    r"""
    Shift every frame of a field by its own, not necessarily whole, number of pixels.

    $$
    u(\mathbf{r} - \mathbf{f}) = \mathcal{F}^{-1}\left\lbrace \mathcal{F}\lbrace u\rbrace\, e^{-2\pi i\,\mathbf{q}\cdot\mathbf{f}}\right\rbrace
    $$

    Whole pixels give a cyclic roll. It is differentiable in `field` and `shift`.

    Args:
        field (torch.Tensor):
            Complex field of shape `(batch or 1, ..., H, W)`.

        shift (torch.Tensor):
            Real `(rows, columns)` shifts $\mathbf{f}$ in pixels, shape `(batch, 2)`.

    Returns:
        torch.Tensor:
            Shifted field of shape `(batch, ..., H, W)`.
    """

    def ramp(size, pixels):  # exp(-2 pi i q f), shape (batch, size)
        q = torch.fft.fftfreq(size, dtype=torch.float64, device=field.device)
        return torch.exp(-2j * math.pi * pixels.double()[:, None] * q).to(field.dtype)

    height, width = field.shape[-2:]
    ramps = ramp(height, shift[:, 0])[:, :, None] * ramp(width, shift[:, 1])[:, None]
    # (batch, H, W) -> (batch, 1, ..., 1, H, W), one ramp for all states of a frame
    ramps = ramps.view(len(shift), *[1] * (field.ndim - 3), height, width)
    return torch.fft.ifft2(torch.fft.fft2(field) * ramps)


def _one_frame_if_shared(probe):
    """Return one frame of the probe if all frames share it, else the probe.

    `SharedProbe` returns one probe repeated for every frame of the batch,
    without copying it. A shift or $|P|^2$ on that would make a real copy per
    frame. Done on one frame, it is computed once and still multiplies with
    every frame.
    """
    # stride 0 on the frame axis: every frame points to the same memory.
    if probe.shape[0] > 1 and probe.stride(0) == 0:
        return probe[:1]
    return probe


def _power_of_two(value):
    value = float(value)
    if not math.isfinite(value) or value <= 0:
        raise ValueError("Probe scale must be positive and finite.")
    return 2.0 ** round(math.log2(value))


class PtychographyModel(torch.nn.Module):
    r"""
    Single-slice CPM forward model with six-axis object and probe storage.

    For scan frame $j$ with patch origin $\mathbf{x}_j$, the predicted
    intensity is

    $$
    I_j = \sum_{a=1}^{n_{\mathrm{osm}}} \sum_{m=1}^{n_{\mathrm{psm}}} \left|\mathcal{D}\left\lbrace O_a(\mathbf{r} + \mathbf{x}_j)\,P_m(\mathbf{r})\right\rbrace \right|^2 + b,
    $$

    where $O_a$ are the object states, $P_m$ the probe states, $\mathcal{D}$
    the propagation and $b$ the optional detector background. Every pair
    $(a, m)$ is a mutually incoherent channel: intensities add, fields do not.

    The object has shape `(nlambda, nosm, 1, nslice, No, No)` and the shared
    probe has shape `(nlambda, 1, npsm, 1, Np, Np)`. Their singleton axes
    broadcast, so the detector fields hold all pairs, with shape
    `(batch, nlambda, nosm, npsm, nslice, Np, Np)`. Any number of object and
    probe states is supported; wavelengths and slices are still restricted
    to one.

    `background` is an optional incoherent detector background added to every
    predicted frame, a scalar or one `(Np, Np)` image in centered pixel
    order, like `forward`'s output. It is an ordinary parameter, so it stays fixed unless
    selected for estimation.

    The scan geometry has two more parameters: `position_offsets` $\mathbf{d}_j$
    (selected as `"positions"`), in object pixels, and `distance` $\zeta$, the
    relative change of the propagation distance, $z = (1 + \zeta)\,z_o$. Both
    are created by `set_geometry` and count from the geometry given there. See
    `scan_positions` for how they move the patches.

    Args:
        object_field (array_like):
            Complex six-axis object.

        probe (SharedProbe):
            Probe module.

        positions (array_like):
            Integer patch origins of shape `(frames, 2)` in object pixels.

    Examples:
        ```python
        import torch

        indices = torch.arange(4, device=engine.device)
        engine.model(indices)  # (4, Np, Np) predicted intensity, centered order

        # Custom physics: subclass the model and return it from createModel().
        from PtyLab.Engines.GradientEngine import PtychographyModel, SharedProbe


        class MyModel(PtychographyModel):
            def forward(self, indices):
                return 0.9 * super().forward(indices)  # detector efficiency


        class MyEngine(GradientEngine):
            def createModel(self):
                r = self.reconstruction
                return MyModel(r.object, SharedProbe(r.probe), r.positions)
        ```
    """

    # Registered buffers; patch_origins is filled in by set_positions.
    patch_offsets: torch.Tensor
    patch_origins: torch.Tensor
    # None until set_geometry.
    scan: Any
    position_offsets: Any
    distance: Any

    def __init__(self, object_field, probe, positions):
        super().__init__()
        self.object = torch.nn.Parameter(
            torch.as_tensor(object_field, dtype=torch.complex64)
        )
        self.probe = probe
        # Flat object offsets of one probe-sized patch, fixed by the two grids.
        height, width = probe.field.shape[-2:]
        offsets = (
            torch.arange(height)[:, None] * self.object.shape[-1]
            + torch.arange(width)[None, :]
        )
        self.register_buffer("patch_offsets", offsets, persistent=False)
        self.register_buffer("positions", None, persistent=False)
        self.register_buffer("patch_origins", None, persistent=False)
        self.register_buffer("scan", None, persistent=False)
        self.register_parameter("background", None)
        # Created by set_geometry, when the geometry is estimated.
        self.register_parameter("position_offsets", None)
        self.register_parameter("distance", None)
        self.set_positions(positions)
        # Any callable mapping exit waves to detector fields; see set_propagation.
        self.propagation: Any = None

    @staticmethod
    def validate(reconstruction):
        """
        Validate the supported counts and the canonical six-axis array shapes.

        Args:
            reconstruction (Reconstruction):
                Reconstruction state to check.

        Raises:
            NotImplementedError:
                If there is more than one wavelength or slice.

            ValueError:
                If the object or probe is not a six-axis array.
        """
        recon = reconstruction
        if recon.nlambda != 1 or recon.nslice != 1:
            raise NotImplementedError(
                "PtychographyModel currently requires one wavelength and one slice."
            )
        object_shape = (1, recon.nosm, 1, 1, recon.No, recon.No)
        probe_shape = (1, 1, recon.npsm, 1, recon.Np, recon.Np)
        if recon.object.shape != object_shape or recon.probe.shape != probe_shape:
            raise ValueError(
                "Initialize six-axis object and probe arrays with initializeObjectProbe()."
            )

    def set_positions(self, positions):
        """
        Use fixed, whole-pixel patch origins.

        Args:
            positions (array_like):
                Patch origins of shape `(frames, 2)` in object pixels.
        """
        self.scan = self.position_offsets = self.distance = None
        self.positions = torch.as_tensor(
            positions, dtype=torch.long, device=self.object.device
        )
        # Flat index of each patch's top-left pixel, cached for every gather.
        self.patch_origins = (
            self.positions[:, 0] * self.object.shape[-1] + self.positions[:, 1]
        )

    def set_geometry(self, scan):
        r"""
        Use exact, sub-pixel scan positions, with both geometry parameters at zero.

        Args:
            scan (array_like):
                Scan positions $\mathbf{u}_j$ of shape `(frames, 2)`: the encoder
                positions over the object pixel size, not rounded.
        """
        device = self.object.device
        self.scan = torch.as_tensor(scan, dtype=torch.float64, device=device)
        self.position_offsets = torch.nn.Parameter(
            torch.zeros(len(self.scan), 2, device=device)
        )
        self.distance = torch.nn.Parameter(torch.zeros((), device=device))

    @property
    def _origin(self):
        """Patch origin of the scan position 0, as in `calculate_pixel_positions`."""
        return self.object.shape[-1] // 2 - self.probe.field.shape[-1] // 2

    @property
    def _pixel_stretch(self):
        """Factor on the object pixel size due to the estimated distance."""
        follows = getattr(self.propagation, "pixelFollowsDistance", False)
        return 1 + self.distance.double() if follows else 1.0

    def scan_positions(self):
        r"""
        Return the patch origins in object pixels, differentiable in the geometry.

        $$
        \mathbf{x}_j = \frac{\mathbf{u}_j + \mathbf{d}_j}{a} + \mathbf{c},
        $$

        with the start positions $\mathbf{u}_j$, the offsets $\mathbf{d}_j$ and
        the origin $\mathbf{c}$ of the object grid. For Fraunhofer and Fresnel
        the object pixel $\lambda z / (N\,\mathrm{d}x_d)$ grows with the
        distance and $a = 1 + \zeta$; otherwise $a = 1$.

        Returns:
            torch.Tensor:
                Positions of shape `(frames, 2)`; whole numbers if the geometry
                has not been estimated.
        """
        if self.scan is None:
            return self.positions.double()
        moved = self.scan + self.position_offsets.double()
        return moved / self._pixel_stretch + self._origin

    def constrain_geometry(self):
        r"""
        Remove what the data cannot tell from the offsets, and stay on the object.

        - If the object is estimated too, moving it with all positions changes
          nothing: the mean offset is set to zero.
        - If the distance is estimated and changes the object pixel, it already
          scales the scan: the part of $\mathbf{d}_j$ along $\mathbf{u}_j$ is
          removed, so the encoder's step size is trusted.

        `GradientEngine` calls this after every step on the geometry.
        """
        if self.scan is None:
            return
        with torch.no_grad():
            offsets = self.position_offsets
            if offsets.requires_grad and self.object.requires_grad:
                offsets -= offsets.mean(dim=0)
            follows = getattr(self.propagation, "pixelFollowsDistance", False)
            if offsets.requires_grad and self.distance.requires_grad and follows:
                scan = self.scan - self.scan.mean(dim=0)
                scale = (scan * offsets).sum() / scan.square().sum().clamp_min(1e-12)
                offsets -= scale * scan
            # A patch must round to an origin on the object, here and after export.
            limit = self.object.shape[-1] - self.probe.field.shape[-1] + 0.49
            positions = self.scan_positions()
            excess = positions - positions.clamp(-0.49, limit)
            offsets -= excess * self._pixel_stretch

    def set_propagation(self, propagation):
        """
        Set the callable that maps exit waves to detector fields.

        Args:
            propagation (callable):
                Maps exit waves to complex detector fields in centered pixel
                order, like `KernelPropagator`.
        """
        self.propagation = propagation

    def set_background(self, background):
        """
        Replace the detector background, or remove it.

        Args:
            background (float or array_like or None):
                Real scalar or one-frame image in centered pixel order,
                copied to the object's device as float32. None removes it.
        """
        if background is None:
            self.background = None
            return
        self.background = torch.nn.Parameter(
            torch.as_tensor(background, dtype=torch.float32, device=self.object.device)
            .detach()
            .clone()
        )

    def reset_from_reconstruction(self, reconstruction):
        """
        Import object, probe and positions while preserving parameter identity.

        For an `OPRProbe`, a `reconstruction.probe_stack` in the classic `OPR`
        layout `(nlambda, 1, npsm, 1, Np, Np, frames)` is imported if present;
        otherwise `reconstruction.probe` is copied to every frame.

        Args:
            reconstruction (Reconstruction):
                Source of the object, probe and positions.

        Raises:
            ValueError:
                If the object or probe shape changed.
        """
        obj = torch.as_tensor(
            reconstruction.object, dtype=self.object.dtype, device=self.object.device
        )
        if obj.shape != self.object.shape:
            raise ValueError(
                f"Object shape changed from {tuple(self.object.shape)} to {tuple(obj.shape)}."
            )
        with torch.no_grad():
            self.object.copy_(obj)
        stack = getattr(reconstruction, "probe_stack", None)
        if isinstance(self.probe, OPRProbe) and stack is not None:
            # PtyLab layout (nlambda, 1, npsm, 1, Np, Np, frames) -> frames first.
            stack = torch.as_tensor(np.asarray(stack)).movedim(-1, 0)
            self.probe.reset_from_array(stack)
        else:
            self.probe.reset_from_array(reconstruction.probe)
        self.set_positions(reconstruction.positions)

    def patch_indices(self, indices):
        """
        Return the flat object indices of the patches of a batch.

        Args:
            indices (torch.Tensor):
                Frame indices of the batch.

        Returns:
            torch.Tensor:
                Flat indices of shape `(batch, Np, Np)`.
        """
        origins = self.patch_origins
        if self.scan is not None:
            rows, columns = self.scan_positions().detach().round().long().unbind(-1)
            origins = rows * self.object.shape[-1] + columns
        return origins[indices, None, None] + self.patch_offsets

    def object_patches(self, indices):
        """
        Gather the object patches of a batch.

        Args:
            indices (torch.Tensor):
                Frame indices of the batch.

        Returns:
            torch.Tensor:
                Patches with the batch axis followed by the six physical axes.
        """
        flat = self.patch_indices(indices)
        patches = self.object.flatten(-2).index_select(-1, flat.reshape(-1))
        return patches.unflatten(-1, flat.shape).movedim(-3, 0)

    def illumination(self, indices):
        r"""
        Return the probe power that the frames of a batch put on the object.

        $$
        D_O(\mathbf{x}) = \sum_{j} \sum_m |P_m(\mathbf{x} - \mathbf{x}_j)|^2,
        $$

        summed over the frames $j$ in `indices` and the probe states $m$.
        Maps of disjoint batches add up to the map of their union.

        Args:
            indices (torch.Tensor):
                Frame indices of the batch.

        Returns:
            torch.Tensor:
                Detached real map of shape `(No, No)`.
        """
        with torch.no_grad():
            # sum_m |P_m|^2: (1 or batch, Np, Np), broadcast to (batch, Np, Np).
            probe = _one_frame_if_shared(self.probe(indices))
            probe_intensity = squared_modulus(probe).sum(dim=(1, 2, 3, 4))
            probe_intensity = probe_intensity.expand(len(indices), -1, -1)
            illumination = torch.zeros(
                math.prod(self.object.shape[-2:]),
                dtype=probe_intensity.dtype,
                device=self.object.device,
            )
            illumination.index_add_(
                0, self.patch_indices(indices).reshape(-1), probe_intensity.reshape(-1)
            )
        return illumination.view(self.object.shape[-2:])

    def gradient_preconditioners(self, indices):
        r"""
        Return diagonal curvature maps for PIE-style preconditioning.

        $$
        D_O(\mathbf{x}) = \sum_{j} \sum_m |P_m(\mathbf{x} - \mathbf{x}_j)|^2,\qquad D_F(\mathbf{r}) = s^2 \sum_{j} \sum_a |O_a(\mathbf{r} + \mathbf{x}_j)|^2,
        $$

        summed over the frames $j$ in `indices` and over the probe states $m$
        and object states $a$: every object state meets every probe state, so
        each sees the illumination of all the others. One map is shared by all
        states of a tensor. These are the Gauss-Newton
        diagonals for a loss with constant curvature in the detector field, as
        used by PIE-type updates. Both are for the stored parameters: the probe
        map carries the $s^2$ of a scale-free probe, so a preconditioned step
        moves the physical probe independently of $s$. The maps of disjoint
        batches add up to the map of their union, so the engine builds them
        batch by batch.

        Args:
            indices (torch.Tensor):
                Frame indices of the batch.

        Returns:
            dict:
                `"object"`: $D_O$ with the object's shape, and
                `"probe.field"`: $D_F$.
        """
        illumination = self.illumination(indices)
        with torch.no_grad():
            # (batch, nlambda, nosm, 1, nslice, Np, Np): sum object states
            # -> (batch, nlambda, 1, 1, nslice, Np, Np), broadcast over probe states.
            coverage = squared_modulus(self.object_patches(indices))
            coverage = coverage.sum(dim=2, keepdim=True)
            coverage = coverage * getattr(self.probe, "scale", 1.0) ** 2
            field = self.probe.field
            if isinstance(self.probe, OPRProbe):
                # One probe per frame: frame j's map is its own patch,
                # D_F,j = s^2 sum_a |O_a(r + x_j)|^2; frames not in the batch get 0.
                probe_map = torch.zeros(
                    field.shape, dtype=coverage.dtype, device=field.device
                )
                probe_map[indices] = coverage.expand(len(indices), *field.shape[1:])
            else:
                # Shared probe: the maps of all frames add up.
                probe_map = coverage.sum(dim=0).expand(field.shape)
        return {
            "object": illumination.expand(self.object.shape),
            "probe.field": probe_map,
        }

    def exit_waves(self, patches, probe, indices):
        r"""
        Return the exit waves $O(\mathbf{r} + \mathbf{x}_j)\,P(\mathbf{r})$ of a batch.

        Whole-pixel positions need only the product. Otherwise, with
        $\mathbf{x}_j = \mathbf{n}_j + \mathbf{f}_j$ and the patch cut at the
        nearest pixel $\mathbf{n}_j$, the shift $T_{\mathbf{f}}$ of
        `fourier_shift` moves the probe instead of the object,

        $$
        \psi_j = T_{-\mathbf{f}_j}\left\lbrace O(\mathbf{r} + \mathbf{n}_j)\; T_{\mathbf{f}_j}P\right\rbrace,
        $$

        since the probe falls off to zero in its window and an object patch
        does not. The outer shift is left out for Fraunhofer, where it does not
        change the intensity.

        Args:
            patches (torch.Tensor):
                Object patches from `object_patches`.

            probe (torch.Tensor):
                Probe of the batch, or one frame of it if all are equal.

            indices (torch.Tensor):
                Frame indices of the batch.

        Returns:
            torch.Tensor:
                Exit waves with all state axes, in the pixel order of the inputs.
        """
        if self.scan is None:
            return patches * probe
        positions = self.scan_positions()[indices]
        fraction = positions - positions.detach().round()
        waves = patches * fourier_shift(probe, fraction)
        if getattr(self.propagation, "propagator", None) == "fraunhofer":
            return waves
        return fourier_shift(waves, -fraction)

    def _propagate(self, propagation, waves):
        """Apply `propagation`, at the estimated distance if there is one."""
        if self.distance is not None and self.distance.requires_grad:
            return propagation(waves, 1 + self.distance.double())
        return propagation(waves)

    def detector_fields(self, indices):
        """
        Return the complex detector fields of a batch.

        Args:
            indices (torch.Tensor):
                Frame indices of the batch.

        Returns:
            torch.Tensor:
                Detector fields with all state axes retained.

        Raises:
            RuntimeError:
                If no propagation is set.
        """
        if self.propagation is None:
            raise RuntimeError("Set model propagation before forwarding data.")
        patches = self.object_patches(indices)
        waves = self.exit_waves(patches, self.probe(indices), indices)
        return self._propagate(self.propagation, waves)

    def forward(self, indices):
        r"""
        Return the predicted detector intensity of a batch, plus any background.

        Args:
            indices (torch.Tensor):
                Frame indices of the batch.

        Returns:
            torch.Tensor:
                Intensity of shape `(batch, Np, Np)`, in centered pixel order.

        Notes:
            For a propagation built on centered FFTs (`KernelPropagator` with
            `centered`), the shifts are moved to smaller tensors. With
            $S$ = `fftshift` and $K$ = `KernelPropagator.unshifted`,

            $$
            I_j = S\Big(\sum_{a,m} \big|K\lbrace S^{-1}O_a(\mathbf{r} + \mathbf{x}_j)\; S^{-1}P_m(\mathbf{r})\rbrace\big|^2\Big),
            $$

            using $S^{-1}(OP) = S^{-1}O\,S^{-1}P$ and $|Su|^2 = S|u|^2$. The
            values are the same, but fewer and smaller tensors are shifted,
            which is faster with several probe modes. `detector_fields` keeps
            the centered fields; to change the physics, override `forward`
            and call `super().forward`.
        """
        if getattr(self.propagation, "centered", False):
            # S^{-1}(O P) = S^{-1}O S^{-1}P; a shared probe is shifted once, not per frame.
            patches = torch.fft.ifftshift(self.object_patches(indices), dim=(-2, -1))
            probe = _one_frame_if_shared(self.probe(indices))
            probe = torch.fft.ifftshift(probe, dim=(-2, -1))
            waves = self.exit_waves(patches, probe, indices)
            fields = self._propagate(self.propagation.unshifted, waves)
            # |S u|^2 = S |u|^2: shift the mode-summed real intensity, (batch, Np, Np).
            intensity = squared_modulus(fields).sum(dim=(1, 2, 3, 4))
            intensity = torch.fft.fftshift(intensity, dim=(-2, -1))
        else:
            fields = self.detector_fields(indices)
            intensity = squared_modulus(fields).sum(dim=(1, 2, 3, 4))
        if self.background is not None:
            intensity = intensity + self.background
        return intensity
