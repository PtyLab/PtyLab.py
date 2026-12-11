# Parameter Reference

`Params` holds the settings shared by all engines. Create it once and pass it to both the `Reconstruction` and the engine.

```python
from PtyLab import Params

params = Params()
params.propagatorType = "Fraunhofer"
params.positionOrder = "random"
params.orthogonalizationSwitch = True
```



**Symbols used below.** $O$ is the object, $P$ the probe, $\psi = P\,O_j$ the exit wave at scan position $j$ and $\Psi$ its field at the detector. $I_{\mathrm{m}}$ is the measured and $I_{\mathrm{e}} = \sum_{\mathrm{modes}} |\Psi|^2$ the estimated detector intensity. $J$ is the number of scan positions, $N_p$ the probe array size and $d_{xp}$ the probe-plane pixel size. $\mathcal{F}$ is the centred unitary 2D Fourier transform.

---

## Propagation

??? param "`propagatorType` = `"Fraunhofer"`: how the exit wave reaches the detector"
    Selects the propagator used by `object2detector` and `detector2object`. The name is not case sensitive, and `params.propagator` is an alias.

    | Value | Model | Use when |
    |-------|-------|----------|
    | `"Fraunhofer"` | $\Psi = \mathcal{F}[\psi]$ | Far field. The usual choice. |
    | `"Fresnel"` | $\Psi = \mathcal{F}[\psi\, Q]$, $\quad Q = e^{i\pi(x^2+y^2)/(\lambda z_o)}$ | Intermediate distance, where the quadratic phase across the sample matters. |
    | `"ASP"` | $\Psi = \mathcal{F}^{-1}\!\left[H\,\mathcal{F}[\psi]\right]$ | Near field, same pixel size in both planes. |
    | `"scaledASP"` | $\Psi = \mathcal{F}^{-1}\!\left[Q_2\,\mathcal{F}[Q_1\psi]\right]$ | Near field with different pixel sizes in sample and detector plane. |
    | `"polychromeASP"`, `"scaledPolychromeASP"`, `"twoStepPolychrome"` | ASP variants per wavelength | Several wavelengths (`nlambda > 1`). |

    The angular spectrum transfer function is

    $$
    H(f_x, f_y) = \exp\!\left(i 2\pi z_o \sqrt{\lambda^{-2} - f_x^2 - f_y^2}\right),
    $$

    band-limited to avoid aliasing. $z_o$ is the sample–detector distance and $(f_x, f_y)$ the spatial frequencies. Fraunhofer holds when the Fresnel number $N_F = a^2/(\lambda z_o) \ll 1$, with $a$ the beam radius.

    Transfer functions are cached. Call `PtyLab.Operators.Operators.clear_cache()` if you change $z_o$, $\lambda$ or the sampling by hand.

    **Paper:** band-limited $H$: [Matsushima & Shimobaba, Opt. Express 17, 19662 (2009)](https://doi.org/10.1364/OE.17.019662). `"twoStepPolychrome"` (angular spectrum over $z_o(1-\lambda_0/\lambda)$, then Fresnel at $\lambda_0$, so all wavelengths share one detector grid): supplement of [Loetgering et al., Optica 8, 130 (2021)](https://doi.org/10.1364/OPTICA.410007).

??? param "`fftshiftSwitch` = `False`: store detector data in FFT order to skip shifts"
    When `True`, the engine applies `ifftshift` once to the ptychogram (and to `W`, `emptyBeam` and `PSD` when present). Each propagation then calls the FFT without the `fftshift` pair around it, which is slightly faster.

    - Works only with `"Fraunhofer"` and `"Fresnel"`. `"ASP"` and `"scaledASP"` raise a `ValueError`.
    - The data are shifted in place, and `params.fftshiftFlag` records that they are. Setting the switch back to `False` shifts them back at the next engine start.

---

## Scan and update order

??? param "`positionOrder` = `"random"`: order in which scan positions are visited"
    | Value | Order |
    |-------|-------|
    | `"sequential"` | Positions in the order of the data, every iteration. |
    | `"random"` | In order for the first two iterations, then shuffled anew each iteration. Usually converges more robustly. |
    | `"NA"` | Sorted by distance $\sqrt{(y_j-\bar y)^2 + (x_j-\bar x)^2}$ from the scan centre, closest first. Meant for FPM: bright-field images (small illumination angles) come before the noisier dark-field images. |

??? param "`objectUpdateStart`, `probeUpdateStart` = `1`: first iteration with updates"
    Kept for compatibility with old scripts. The classic engines do not read them at present, so object and probe are updated from the first iteration.

    `GradientEngine` raises an error for any value other than `1`. There, choose which tensors are estimated with `engine.parameters` (see [Differentiable Ptychography](../differentiable/overview.md)).

---

## Momentum

??? param "`momentumAcceleration` = `False`: engine uses momentum (set by the engine)"
    `mPIE` and `mqNewton` set this to `True` themselves. Setting it on `ePIE` does not add momentum. The flag tells shared code (`orthogonalization`, `comStabilization`) to transform the momentum buffers together with object and probe, so they stay in the same basis.

    The momentum step of `mPIE`, applied now and then during the scan loop, is

    $$
    M^{(n)} = \left(X_{\mathrm{buffer}} - X^{(n)}\right) + \eta\, M^{(n-1)}, \qquad X^{(n+1)} = X^{(n)} - \gamma\, M^{(n)},
    $$

    for $X = O$ and $X = P$. $X_{\mathrm{buffer}}$ is the estimate at the previous momentum step, $\eta$ is `engine.frictionM` (0.7) and $\gamma$ is `engine.feedbackM` (0.3). These two are engine attributes, not `Params`.

    **Paper:** [Maiden, Johnson & Li, Optica 4, 736 (2017)](https://doi.org/10.1364/OPTICA.4.000736).

---

## Intensity projection

??? param "`intensityConstraint` = `"standard"`: rule that enforces the measured intensity"
    At each scan position the detector field is rescaled, $\Psi' = f\,\Psi$, and propagated back. The factor $f$ depends on the rule ($\epsilon = 10^{-10}$):

    | Value | Factor $f$ | Notes |
    |-------|------------|-------|
    | `"standard"` | $\sqrt{I_{\mathrm{m}} / (I_{\mathrm{e}} + \epsilon)}$ | Modulus projection. The default and the safest choice. |
    | `"poisson"` | $I_{\mathrm{m}} / (I_{\mathrm{e}} + \epsilon)$ | Stronger correction, without the square root. |
    | `"exponential"` | $w\sqrt{I_{\mathrm{m}}/(I_{\mathrm{e}}+\epsilon)} + (1-w)$, $\; w = e^{-0.05\,\lvert I_{\mathrm{m}}-I_{\mathrm{e}}\rvert/(I_{\mathrm{e}}+\epsilon)}$ | Damps the update at pixels with a large mismatch, such as outliers. |
    | `"fluctuation"` | $\tfrac{1+a}{2}\, I_{\mathrm{m}}/(I_{\mathrm{e}}+\epsilon)$, $\; a = \sum I_{\mathrm{m}} I_{\mathrm{e}} / \sum I_{\mathrm{m}}^2$ | Allows a per-frame intensity scale $a$, for a source whose power fluctuates. |
    | `"interferometric"` | standard $f$ with $I_{\mathrm{e}} = \lvert\Psi + R\rvert^2$ | Adds a reference wave $R$ (`reconstruction.reference`) that is estimated too. See the [interferometric example](../examples/example_interferometricIntensityConstraint.md). |

    **Paper:** `"interferometric"`: the external reference wave model is from [Loetgering et al., Opt. Express 31, 13763 (2023)](https://doi.org/10.1364/OE.485370), Sec. 5.9; using the surface reflection as $R$ is from [Du et al., Opt. Lett. 46, 1337 (2021)](https://doi.org/10.1364/OL.416144). `"fluctuation"`: a scale per frame for source fluctuations is from [Marchesini et al., Inverse Problems 29, 115009 (2013)](https://doi.org/10.1088/0266-5611/29/11/115009); here $a$ is a least-squares fit per frame.

??? param "`backgroundModeSwitch` = `False`: estimate an additive detector background"
    Adds a background $B$ (shape $N_p \times N_p$, start value 0.1) to the model, $I_{\mathrm{e}} \leftarrow I_{\mathrm{e}} + B$. After each projection the background is updated with the projection factor $f$:

    $$
    B \leftarrow B\left(1 + \frac{\sqrt{f} - 1}{J}\right)^2 .
    $$

    The $1/J$ makes the background change slowly, as it is shared by all $J$ frames. The result is in `reconstruction.background`.

    **Paper:** the background is treated as an extra mixed state with a constant object: [P. Li, PhD thesis, University of Sheffield (2016)](https://etheses.whiterose.ac.uk/id/eprint/16713/), Sec. 5.2, Eq. (5.15).

??? param "`adaptiveDenoisingSwitch` = `False`: subtract an estimated noise floor"
    Before the projection, a global noise level is taken from the mean amplitude mismatch and removed from the measured amplitude:

    $$
    n = \left|\left\langle \sqrt{I_{\mathrm{m}}} - \sqrt{I_{\mathrm{e}}} \right\rangle\right|, \qquad I_{\mathrm{m}} \leftarrow \max\!\left(\sqrt{I_{\mathrm{m}}} - n,\; 0\right)^2 .
    $$

    Useful for data with a flat noise floor that was not subtracted.

    **Paper:** separating noise by the amplitude difference $\sqrt{I_{\mathrm{m}}} - \sqrt{I_{\mathrm{e}}}$ during the iterations is from [Fan et al., Opt. Commun. 404, 23 (2017)](https://doi.org/10.1016/j.optcom.2017.05.026), Sec. 2.2. There it acts per pixel with an adaptive threshold; here it is one global level $n$.

??? param "`FourierMaskSwitch` = `False`: use a detector mask `W`"
    Uses the mask `experimentalData.W` (1 = trusted pixel, 0 = ignore), for example to exclude a beam stop or dead pixels. Where it acts:

    - The error metric weights each pixel by $W$.
    - The empty-beam constraint, the background update and the `"fluctuation"` scale use only pixels inside $W$.
    - With `CPSCswitch`, after five iterations pixels outside $W$ are left free: $f \leftarrow W f + (1 - W)$.

??? param "`CPSCswitch` = `False`, `CPSCupsamplingFactor` = `None`: reconstruct on a finer detector grid"
    Constrained pixel sum (CPSC) models each measured detector pixel as the sum of $s \times s$ sub-pixels, with $s$ = `CPSCupsamplingFactor` (required). The detector grid becomes $s N_d$ pixels of size $d_{xd}/s$, and the probe is zero-padded to match. This enlarges the real-space field of view while keeping the resolution.

    For each block $(m, n)$ of sub-pixels, the estimate is rescaled so its sum matches the measured pixel:

    $$
    S_{mn} = \frac{I^{\mathrm{LR}}_{\mathrm{m},mn}}{\sum_{(i,j)\in mn} I_{\mathrm{e}}(i,j) + \epsilon}, \qquad I^{\mathrm{HR}}_{\mathrm{m}}(i,j) = I_{\mathrm{e}}(i,j)\, S_{mn} .
    $$

    $I^{\mathrm{HR}}_{\mathrm{m}}$ then replaces $I_{\mathrm{m}}$ in the intensity projection.

    **Paper:** [Batey et al., Phys. Rev. A 89, 043812 (2014)](https://doi.org/10.1103/PhysRevA.89.043812).

---

## Probe constraints

??? param "`probePowerCorrectionSwitch` = `False`: scale the probe to the measured power"
    At the start and after every iteration the probe is rescaled to the power of the brightest frame:

    $$
    P \leftarrow \frac{P}{\sqrt{\sum |P|^2}}\, \sqrt{\max_j \sum_{x,y} I_{\mathrm{m},j}(x,y)} .
    $$

    The sum runs over all modes and pixels. Shape and phase are kept. It cannot be combined with `modulusEnforcedProbeSwitch` (`ValueError`).

??? param "`probeSpectralPowerCorrectionSwitch` = `False`: scale each wavelength to a known spectrum"
    For multi-wavelength data, rescales the probe at each wavelength $\ell$ to the measured spectral weight $s_\ell$ (`experimentalData.spectralPower`):

    $$
    P_\ell \leftarrow P_\ell\, \frac{s_\ell \sqrt{\max_j \sum I_{\mathrm{m},j}}}{\sqrt{\sum |P_\ell|^2}} .
    $$

    **Paper:** a known spectrum as a constraint in multi-wavelength ptychography, [Batey, Claus & Rodenburg, Ultramicroscopy 138, 13 (2014)](https://doi.org/10.1016/j.ultramic.2013.12.003).

??? param "`modulusEnforcedProbeSwitch` = `False`: enforce a measured empty-beam image"
    Needs `experimentalData.emptyBeam`, the detector intensity without sample. After each iteration the probe is propagated to the detector, its modulus is replaced by the measured one, and it is propagated back:

    $$
    \Psi_P \leftarrow \Psi_P \sqrt{\frac{I_{\mathrm{empty}}}{\sum_{\mathrm{modes}} |\Psi_P|^2 + \epsilon}} .
    $$

    The phase is kept. With `FourierMaskSwitch`, only pixels inside $W$ are changed. Not together with `probePowerCorrectionSwitch`.

    **Paper:** [Gardner et al., Nat. Photonics 11, 259 (2017)](https://doi.org/10.1038/nphoton.2017.33), Eqs. (3)–(4).

??? param "`probeBoundary` = `False`: hard circular support"
    Multiplies the probe after each iteration by a circle of diameter $1.2\times$ `experimentalData.entrancePupilDiameter`. Everything outside is set to zero. Use it when the pupil size is known, for example with a pinhole.

??? param "`absorbingProbeBoundary` = `False`, `absorbingProbeBoundaryAleph` = `0.05`: soft edge for the probe"
    Damps the probe near the array edge with a super-Gaussian window, so energy that wraps around the periodic FFT boundary is absorbed:

    $$
    W_P(x,y) = \exp\!\left[-\left(\frac{x^2+y^2}{2\sigma^2}\right)^{10}\right], \qquad \sigma = \frac{3}{4}\,\frac{N_p d_{xp}}{2.355},
    $$

    $$
    P \leftarrow (1-a)\,P + a\,P\,W_P, \qquad a = \texttt{absorbingProbeBoundaryAleph}.
    $$

??? param "`probeSmoothenessSwitch` = `False`: smooth the probe amplitude"
    Blurs $|P|$ with a Gaussian of width $w$ pixels and keeps the phase, then blends with the current probe:

    $$
    P \leftarrow a\,\bigl(G_w * |P|\bigr)\, e^{i\arg P} + (1-a)\,P .
    $$

    | Setting | Default | Symbol |
    |---------|---------|--------|
    | `probeSmoothenessWidth` | `3` | $w$, Gaussian width in pixels |
    | `probeSmoothnessAleph` | `0.05` | $a$, weight of the smoothed probe |

??? param "`absProbeSwitch` = `False`, `absProbeBeta` = `0.01`: push the probe towards real, positive values"
    $$
    P \leftarrow (1-\beta)\,P + \beta\,|P| .
    $$

    Removes the probe phase slowly. Use only when the illumination is known to be flat in phase.

??? param "`binaryProbeSwitch` = `False`: push the probe towards an on/off support"
    Sets weak pixels to zero and blends:

    $$
    P_t = \begin{cases} P & |P| \ge t \max|P| \\ 0 & \text{otherwise} \end{cases}, \qquad P \leftarrow (1-a)\,P + a\,P_t .
    $$

    | Setting | Default | Symbol |
    |---------|---------|--------|
    | `binaryProbeThreshold` | `0.1` | $t$, fraction of the peak amplitude |
    | `binaryProbeAleph` | `0.1` | $a$, blend weight |

??? param "`comStabilizationSwitch` = `False`: keep the probe centred"
    Object and probe can drift together inside their arrays without changing the data fit. This setting measures the probe centre of mass

    $$
    x_c = \frac{\sum X_p\, |P|^2}{d_{xp}\sum |P|^2}, \qquad y_c = \frac{\sum Y_p\, |P|^2}{d_{xp}\sum |P|^2}
    $$

    (rounded to whole pixels, first mode, last slice) and, if it is off by more than one pixel, rolls probe and object by $(-y_c, -x_c)$. `True` runs it every iteration; an integer $N$ runs it every $N$ iterations.

??? param "`couplingSwitch` = `False`, `couplingAleph` = `0.5`: couple neighbouring wavelengths"
    For `nlambda > 1`, each probe is blended with its spectral neighbours, assuming the probe changes slowly with wavelength:

    $$
    P_\ell \leftarrow (1-a)\,P_\ell + a\,\frac{P_{\ell-1} + P_{\ell+1}}{2},
    $$

    with only the single neighbour at the first and last wavelength. $a$ = `couplingAleph`.

    **Paper:** spectral regularization in [Loetgering et al., Optica 8, 130 (2021)](https://doi.org/10.1364/OPTICA.410007).

??? param "`weigh_probe_updates_by_intensity` = `False`: weaker probe updates from dim frames (mPIE)"
    In `mPIE`, scales the probe update at frame $j$ by

    $$
    w_j = \frac{\bar I_j}{\langle \bar I \rangle + 2\,\mathrm{std}(\bar I)},
    $$

    where $\bar I_j$ is the mean intensity of frame $j$. Dim frames, for example at the edge of the sample, then change the probe less.

---

## Object constraints

??? param "`objectSmoothenessSwitch` = `False`: smooth the object amplitude"
    Same operation as the probe version, applied to $O$:

    $$
    O \leftarrow a\,\bigl(G_w * |O|\bigr)\, e^{i\arg O} + (1-a)\,O .
    $$

    | Setting | Default | Symbol |
    |---------|---------|--------|
    | `objectSmoothenessWidth` | `2` | $w$, Gaussian width in pixels |
    | `objectSmoothnessAleph` | `0.01` | $a$, weight of the smoothed object |

??? param "`absObjectSwitch` = `False`, `absObjectBeta` = `0.01`: push the object towards amplitude only"
    $$
    O \leftarrow (1-\beta)\,O + \beta\,|O| .
    $$

    For pure absorption samples, where the object phase should be flat.

??? param "`objectTVregSwitch` = `False`: total variation in the object update (ePIE, mPIE)"
    Adds a total variation (TV) step to the engine's own object update, which favours piecewise flat objects and suppresses noise:

    $$
    O_j' = U_{\mathrm{engine}}(O_j, \Delta\psi_j) + \lambda\,\beta_O\, \nabla\!\cdot\!\left(\frac{\nabla O_j}{\sqrt{|\nabla O_j|^2 + \epsilon}}\right).
    $$

    $U_{\mathrm{engine}}$ is the usual ePIE or mPIE update, $\beta_O$ is `engine.betaObject`, $\epsilon = 10^{-2}$ and $\lambda$ is the step size below.

    | Setting | Default | Meaning |
    |---------|---------|---------|
    | `objectTVregStepSize` | `1e-3` | $\lambda$, TV strength |
    | `objectTVfreq` | `5` | Use the TV update in every 5th iteration |

??? param "`objectContrastSwitch` = `False`: dim the object outside the scanned area"
    $$
    O \leftarrow 0.995\,O + 0.005\,\bigl\langle |O| \bigr\rangle_{\mathrm{ROI}} .
    $$

    Slowly pulls never-scanned regions towards the mean amplitude inside the scanned region, so the display contrast is set by the sample.

??? param "`l2reg` = `False`: shrink object and probe each iteration"
    $$
    O \leftarrow (1 - a_O)\,O, \qquad P \leftarrow (1 - a_P)\,P .
    $$

    Regions that the data keep updating recover at once; regions without data decay to zero, as with an L2 penalty.

    | Setting | Default | Symbol |
    |---------|---------|--------|
    | `l2reg_object_aleph` | `0.001` | $a_O$ |
    | `l2reg_probe_aleph` | `0.01` | $a_P$ |

    Combined with `TV_autofocus`, this often collapses the probe to a focal spot.

---

## Mixed states

??? param "`orthogonalizationSwitch` = `False`, `orthogonalizationFrequency` = `10`: orthogonalize the modes"
    With several probe modes (`npsm > 1`), the modes are made orthogonal every `orthogonalizationFrequency` iterations, separately for each wavelength and slice. The new modes are mixtures of the old ones,

    $$
    P'_k = \sum_l U_{kl}\, P_l ,
    $$

    with $U$ from the eigen-decomposition of the mode overlap matrix. The modes come out sorted by power $\lambda_k$, which makes them easy to read. The probe purity is

    $$
    \mu = \sqrt{\sum_k \tilde\lambda_k^2}, \qquad \tilde\lambda_k = \frac{\lambda_k}{\sum_l \lambda_l},
    $$

    stored in `reconstruction.purityProbe`. $\mu = 1$ means one coherent mode. With a single probe mode but several object modes (`nosm > 1`), the object modes are orthogonalized instead.

    **Paper:** mixed states, [Thibault & Menzel, Nature 494, 68 (2013)](https://doi.org/10.1038/nature11806).

---

## Position correction

??? param "`positionCorrectionSwitch` = `False`: refine the scan positions (mPIE, mqNewton)"
    Corrects encoder errors during the reconstruction. At each scan position the updated object patch is cross-correlated with the object at small trial shifts $(\Delta y_k, \Delta x_k)$; the correlation $C_k$ gives a step direction

    $$
    g_x = \beta \sum_k \frac{C_k - \bar C}{\lVert O_{\mathrm{patch}}\rVert_2^2}\, \Delta x_k
    $$

    (and $g_y$ alike), accumulated with momentum in $D_j$. After each iteration the positions move:

    $$
    \mathbf r_j \leftarrow \mathbf r_j - \alpha\, D_j\, d_{xo},
    $$

    and the scan is recentred on the mean encoder position. The result is in `reconstruction.encoder_corrected`.

    | Setting | Default | Meaning |
    |---------|---------|---------|
    | `positionCorrectionSwitch_radius` | `1` | Search radius in pixels. Below 2, the 3×3 neighbour shifts are tested directly; larger values use an FFT cross-correlation. |
    | `map_position_to_z_change` | `False` | Experimental: turn a common scaling of the corrected scan into a change of $z_o$. Do not use. |

    See the [position correction example](../examples/example_LateralPositionCorrection.md).

    **Paper:** [Zhang et al., Opt. Express 21, 13592 (2013)](https://doi.org/10.1364/OE.21.013592).

---

## Orthogonal probe relaxation (OPR)

Used only by the `OPR` engine. See the [OPR example](../examples/example_OPR.md).

**Paper:** [Odstrčil et al., Opt. Express 24, 8360 (2016)](https://doi.org/10.1364/OE.24.008360).

??? param "`OPR_modes` = `[0]`, `OPR_subspace` = `4`, `OPR_alpha` = `0.05`: probe that varies across the scan"
    OPR keeps one probe $P_j$ per scan position and limits how they vary. For each selected mode, the probes form the columns of $A = [P_1, \dots, P_J]$, which is replaced by its rank-$K$ approximation:

    $$
    A \approx U_K S_K V_K^\dagger, \qquad P_j = \sum_{k=1}^{K} c_{kj}\, \Phi_k .
    $$

    The low-rank probes are blended with the current ones:

    $$
    P^{\mathrm{new}} = \alpha\, P^{\mathrm{old}} + (1-\alpha)\, P^{\mathrm{low\text{-}rank}} .
    $$

    | Setting | Default | Meaning |
    |---------|---------|---------|
    | `OPR_modes` | `np.array([0])` | Probe modes that may vary across the scan |
    | `OPR_subspace` | `4` | $K$, number of basis probes $\Phi_k$ |
    | `OPR_alpha` | `0.05` | $\alpha$, larger values let each $P_j$ evolve more freely (range 0 to 1) |

??? param "`OPR_tsvd_type` = `"gram"`: how the truncated SVD is computed"
    | Value | Method |
    |-------|--------|
    | `"gram"` | Rank-$K$ truncation from the $J \times J$ Gram matrix $A^\dagger A$. Same subspace as the full SVD, faster and with much less memory. |
    | `"numpy"` | Full SVD. Exact, slowest. Reproduces results from before version 0.3.0. |
    | `"randomized"` | Randomized SVD. |

??? param "`OPR_orthogonalize_modes` = `True`, `OPR_fast_orthogonalization` = `True`: orthogonal modes at every position"
    With several probe modes, `OPR_orthogonalize_modes` makes the incoherent modes orthogonal at each scan position before the low-rank step. `OPR_fast_orthogonalization` does this in one batched Gram-matrix operation. It gives the same mode powers and subspace; single mode vectors can differ only when two modes have almost equal power.

??? param "`OPR_neighbor_constraint` = `False`: smooth probe changes along the scan"
    Averages the coefficients $c_{kj}$ over neighbouring scan positions. The low-rank step limits *which* probe changes are allowed; this limits *how fast* they change from one position to the next.

??? param "`OPR_tv` = `False`, `OPR_tv_freq` = `5`: TV object update in OPR"
    Uses the TV object update (see `objectTVregSwitch`) in every `OPR_tv_freq`-th iteration of the `OPR` engine.

---

## Autofocus

??? param "`TV_autofocus` = `False`: refine the sample–detector distance $z_o$"
    Every few iterations, the object (or probe) is propagated to `TV_autofocus_nplanes` planes around the current focus,

    $$
    \Delta z_k = \left(\frac{2k}{n-1} - 1\right) d\,\mathrm{DoF}, \qquad \mathrm{DoF} = \frac{\lambda}{\mathrm{NA}_d^2}, \qquad k = 0, \dots, n-1 .
    $$

    A sharpness metric $m_k$ is computed in the region of interest of each plane. $z_o$ then moves towards the sharper planes, with momentum $v$:

    $$
    v \leftarrow \rho\, v + s \,\frac{\sum_k \Delta z_k\, m_k}{\sum_k m_k}, \qquad z_o \leftarrow \operatorname{clip}\!\left(z_o + v,\; z_{\min},\; z_{\max}\right).
    $$

    The default metric is the total variation $\mathrm{TV} = \sum \sqrt{|\partial_x u|^2 + |\partial_y u|^2 + 10^{-3}}$. CPM only.

    | Setting | Default | Symbol / meaning |
    |---------|---------|------------------|
    | `TV_autofocus_metric` | `"TV"` | $m$: `"TV"`, `"std"`, `"min_std"` (minus the standard deviation) or a callable `f(field) -> float` |
    | `TV_autofocus_what` | `"object"` | Field to focus: `"object"` or `"probe"` |
    | `TV_autofocus_intensityonly` | `False` | Compute the metric on $\lvert u\rvert^2$ instead of the complex field |
    | `TV_autofocus_nplanes` | `11` | $n$, number of test planes |
    | `TV_autofocus_range_dof` | `11` | $d$, half range of the test planes in depths of focus |
    | `TV_autofocus_roi` | `[0.4, 0.6]` | Region of interest as a fraction of the array (`[start, stop]`, or one pair per axis) |
    | `TV_autofocus_stepsize` | `5` | $s$, gain on the focus step |
    | `TV_autofocus_friction` | `0.7` | $\rho$, momentum memory |
    | `TV_autofocus_run_every` | `3` | Run every 3rd iteration |
    | `TV_autofocus_min_z`, `TV_autofocus_max_z` | `None` | $z_{\min}$, $z_{\max}$ in metres; `None` means no limit |

    `TV_autofocus_aleph` is deprecated and has no effect.

    **Paper:** the TV focus metric follows zPIE, [Loetgering et al., Opt. Lett. 45, 2030 (2020)](https://doi.org/10.1364/OL.389492).

---

## Purity calibration

Used only by the `purityPIE` engine. It runs one `mPIE` reconstruction per candidate value and keeps the one whose probe purity $\mu$ (see `orthogonalizationSwitch`) is highest. A wrong $z_o$ or $\lambda$ distorts the geometry and lowers $\mu$. See the [purity calibration example](../examples/example_purityCalibration.md).

**Paper:** [Liu et al., Opt. Lett. 50, 1581 (2025)](https://doi.org/10.1364/OL.543865).

??? param "`purityCalibrationTarget` = `"z"`: what to calibrate"
    `"z"` for the sample–detector distance $z_o$, `"wavelength"` for $\lambda$.

    | Setting | Default | Meaning |
    |---------|---------|---------|
    | `purityAdaptive` | `True` | Adaptive search (below) instead of a fixed grid |
    | `purityMaxEvaluations` | `50` | Upper limit on the number of candidate reconstructions |
    | `puritySeed` | `0` | Random seed each candidate starts from, so candidates differ only in the calibrated value; `None` leaves the random state alone |

??? param "Fixed grid: `purityZScanRange` = `100e-6`, `purityZScanPoints` = `11`"
    With `purityAdaptive = False`, evaluates evenly spaced candidates

    $$
    z_o \in [\,z_{o,0} - R,\; z_{o,0} + R\,]
    $$

    around the initial distance $z_{o,0}$, with $R$ = `purityZScanRange` (metres) and `purityZScanPoints` values. For the wavelength, `purityWavelengthScanRange` = `1e-9` and `purityWavelengthScanPoints` = `11` play the same role. `purityZScanPlot` and `purityWavelengthScanPlot` (`True`) show the purity curve.

??? param "Adaptive search: `purityZInitialStep` = `200e-6` and friends"
    Starts at the current value, finds the direction in which $\mu$ grows, then lengthens the step while $\mu$ keeps rising ($\Delta \leftarrow g\,\Delta$) and shortens it around the best candidate ($\Delta \leftarrow s\,\Delta$). It stops when the step falls below the minimum, the purity gain is below the tolerance, or `purityMaxEvaluations` is reached.

    | z setting | Wavelength setting | Default (z / wavelength) | Symbol |
    |-----------|--------------------|--------------------------|--------|
    | `purityZInitialStep` | `purityWavelengthInitialStep` | `200e-6` / `0.1e-9` | first $\Delta$ |
    | `purityZStepGrowth` | `purityWavelengthStepGrowth` | `1.5` | $g$ |
    | `purityZStepShrink` | `purityWavelengthStepShrink` | `0.5` | $s$ |
    | `purityZMinStep` | `purityWavelengthMinStep` | `20e-6` / `0.01e-9` | smallest $\Delta$ |
    | `purityZPurityTolerance` | `purityWavelengthPurityTolerance` | `1e-5` | smallest useful gain in $\mu$ |

---

## GPU, memory and output

??? param "`gpuSwitch` = `True` if CuPy finds a GPU: run on the GPU"
    Moves the data to the GPU with CuPy at the start of `reconstruct()` and back afterwards. Setting it to `True` without a usable GPU raises an `AttributeError`. `GradientEngine` ignores it and uses `engine.device`. See [Installation](../getting-started/installation.md#verify-gpu-detection) for GPU setup.

??? param "`saveMemory` = `False`: keep one error value per frame"
    By default the engine stores the full detector error map $E_j(x,y) = |I_{\mathrm{m},j} - I_{\mathrm{e},j}|$ for every frame, an array of $J \times N_d \times N_d$ values. With `saveMemory = True` each map is summed at once to $e_j = \sum_{x,y} E_j$. The error history in `reconstruction.error` is the same,

    $$
    e = \sum_j \frac{e_j}{\sum_{x,y} I_{\mathrm{m},j}} ,
    $$

    but `reconstruction.detectorError` is not kept.

??? param "`dump_obj` = `False`: save the object at every iteration"
    Writes the object to `dumps/obj_dump_<iteration>.h5py` (dataset `"Object"`) in the working directory after every iteration. Useful to make a movie of the convergence; uses a lot of disk space for long runs.
