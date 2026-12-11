import logging
import warnings

import numpy as np

logger = logging.getLogger("GPU")


def _check_gpu_availability(verbose=False):
    """Check if GPU and cupy are available."""
    try:
        import cupy

        if cupy.cuda.is_available():
            if verbose:
                logger.info("cupy and CUDA available, switching to GPU")
            return True

    except AttributeError:
        if verbose:
            logger.info("CUDA is unavailable, switching to CPU")
        return False

    except ImportError:
        if verbose:
            logger.info("cupy is unavailable, switching to CPU")
        return False


def _deprecated_param(name, hint=""):
    """Property for a setting that no longer has an effect.

    Reading or setting it raises a `DeprecationWarning`; the value lives in
    `_<name>`, so old scripts that set it still run. The property has no
    docstring, so it stays out of the API docs.
    """
    message = f"`params.{name}` is deprecated and has no effect. {hint}".strip()
    private = "_" + name

    def get(self):
        warnings.warn(message, DeprecationWarning, stacklevel=2)
        return getattr(self, private)

    def set(self, value):
        warnings.warn(message, DeprecationWarning, stacklevel=2)
        setattr(self, private, value)

    return property(get, set)


class Params(object):
    r"""
    Settings shared by all reconstruction engines.

    One `Params` object is passed to the `Reconstruction` and to the engine.
    Its switches choose the propagator, the detector intensity constraint, the
    probe and object constraints run by `BaseEngine.applyConstraints()`,
    position correction, autofocus and GPU use. Engine-specific step sizes,
    such as `betaObject` or `frictionM`, are attributes of the engine instead.

    Every setting, with its default and the equation it computes, is listed in
    the [Parameter Reference](../cpm/configuration.md) of the User Guide.

    Example:
        ```python
        from PtyLab import Params

        params = Params()
        params.propagatorType = "ASP"
        params.orthogonalizationSwitch = True
        params.orthogonalizationFrequency = 10
        ```

    Attributes:
        propagatorType (str):
            Propagator from sample to detector: `"Fraunhofer"` (default),
            `"Fresnel"`, `"ASP"`, `"scaledASP"` or a polychromatic variant.
            `propagator` is an alias.
        fftshiftSwitch (bool):
            Store detector data in FFT order to skip the shifts around each
            FFT. Not allowed with `"ASP"` and `"scaledASP"`. Default `False`.
        intensityConstraint (str):
            Rule that rescales the detector field, $\Psi' = f\,\Psi$. For
            `"standard"` (default), $f = \sqrt{I_{\mathrm{m}} / (I_{\mathrm{e}} + \epsilon)}$.
            Also `"poisson"`, `"exponential"`, `"fluctuation"` and
            `"interferometric"`.
        positionOrder (str):
            Order of the scan positions in each iteration: `"random"`
            (default), `"sequential"` or `"NA"` (closest to the scan centre
            first, for FPM).
        orthogonalizationSwitch (bool):
            Orthogonalize the mixed-state modes every
            `orthogonalizationFrequency` iterations (default 10). Default
            `False`.
        positionCorrectionSwitch (bool):
            Refine the scan positions during `mPIE` and `mqNewton`. Default
            `False`.
        probePowerCorrectionSwitch (bool):
            Rescale the probe to the power of the brightest frame after each
            iteration. Default `False`.
        TV_autofocus (bool):
            Refine the sample–detector distance $z_o$ from a sharpness metric
            of the object. Default `False`.
        saveMemory (bool):
            Keep one error value per frame instead of a full detector error
            map per frame. Default `False`.

    Note:
        Engines write to some fields: `mPIE` and `mqNewton` set
        `momentumAcceleration`, and `fftshiftFlag` records whether the data
        are shifted. Give each run its own copy (`copy.deepcopy(params)`)
        when you compare engines with the same settings.
    """

    # Set by the engines when the data are moved to the GPU; absent until then.
    gpuFlag: int

    def __init__(self):
        # datalogger
        # Total variation regularizerion options
        self.positionCorrectionSwitch_radius = 1
        self.objectTVfreq = 5
        self.objectTVregSwitch = False
        self.objectTVregStepSize = 1e-3

        # other stuff
        self.weigh_probe_updates_by_intensity = False
        self.logger = logging.getLogger("Params")

        # Dump updated object each iteration
        self.dump_obj = False

        # Default settings for switches, settings that involve how things are computed
        self.fftshiftSwitch = False
        # this is an internal setting, tracking wether of not the fftshifts have been done. Do not change this yourself
        self.fftshiftFlag = False
        self.FourierMaskSwitch = False
        self.CPSCswitch = False
        self.CPSCupsamplingFactor = None

        self.intensityConstraint = "standard"  # standard or sigmoid
        self.propagatorType = "Fraunhofer"  # 'Fresnel' 'ASP'
        self.momentumAcceleration = False  # default False, it is turned on in the individual Engines that use momentum
        # Deprecated settings, see the properties below. Set the private names so
        # creating Params does not warn.
        self._adaptiveMomentumAcceleration = False
        self._OPRP = False
        self._SHG_probe = False

        ## Specific reconstruction settings that are the same for all Engines
        self._gpuSwitch = _check_gpu_availability(verbose=True)
        # This only makes sense on a GPU, not there yet
        self.saveMemory = False
        self.probeUpdateStart = 1
        self.objectUpdateStart = 1
        self.positionOrder = "random"  # 'random' or 'sequential' or 'NA'

        ## Swtiches used in applyConstraints method:
        self.orthogonalizationSwitch = False
        self.orthogonalizationFrequency = 10  # probe orthogonalization frequency
        # object regularization
        self.objectSmoothenessSwitch = False
        self.objectSmoothenessWidth = (
            2  # # pixels over which object is assumed fairly smooth
        )
        self.objectSmoothnessAleph = (
            1e-2  # relaxation constant that determines strength of regularization
        )
        self.absObjectSwitch = False  # force the object to be abs-only
        self.absObjectBeta = 1e-2  # relaxation parameter for abs-only constraint
        self.objectContrastSwitch = False  # pushes object to zero outside ROI
        # probe regularization
        self.probeSmoothenessSwitch = False  # enforce probe smootheness
        self.probeSmoothnessAleph = 5e-2  # relaxation parameter for probe smootheness
        self.probeSmoothenessWidth = 3  # loose object support diameter
        self.probeBoundary = False  # probe cut-off based on a window
        self.absorbingProbeBoundary = (
            False  # controls if probe has period boundary conditions (zero)
        )
        self.absorbingProbeBoundaryAleph = 5e-2
        self.probePowerCorrectionSwitch = False  # probe normalization to measured PSD
        self.probeSpectralPowerCorrectionSwitch = (
            False  # probe normalization from experimentalData.probeSpectralPower
        )
        self.modulusEnforcedProbeSwitch = False  # enforce empty beam

        self.absProbeSwitch = False  # force the probe to be abs-only
        self.absProbeBeta = 1e-2  # relaxation parameter for abs-only constraint
        # other
        self.couplingSwitch = False  # couple adjacent wavelengths
        self.couplingAleph = 50e-2  # couple adjacent wavelengths (relaxation parameter)
        self.binaryProbeSwitch = False  # enforce probe to be binary
        self.binaryProbeThreshold = 0.1  # binarize threshold
        self.binaryProbeAleph = 10e-2  # relaxation parameter for binary constraint
        self.backgroundModeSwitch = False  # background estimate
        self.comStabilizationSwitch = False  # center of mass stabilization for probe
        self.PSDestimationSwitch = False
        self.objectContrastSwitch = False  # pushes object to zero outside ROI
        self.positionCorrectionSwitch = False  # position correction for encoder
        self.adaptiveDenoisingSwitch = (
            False  # estimated noise floor to be clipped from raw data
        )

        self.l2reg = False  # l2 regularisation
        self.l2reg_probe_aleph = 0.01  # strength of the regularizer
        self.l2reg_object_aleph = 0.001

        # autofocusing
        # Whether or not to perform TV autofocusing
        self.TV_autofocus = False
        # what to focus: can be 'TV', 'std', 'min_std', or a callable
        self.TV_autofocus_metric = "TV"
        # Only look at the TV of the intensity as a focusing metric
        self.TV_autofocus_intensityonly = False
        # stepsize
        self.TV_autofocus_stepsize = 5
        # Deprecated, see the TV_autofocus_aleph property below.
        self._TV_autofocus_aleph = 0.01
        # Region of interest. Can either be in pixels or in a fraction of No/ Np
        self.TV_autofocus_roi = [0.4, 0.6]
        # Propagation range in depths of focus
        self.TV_autofocus_range_dof = 11
        # Friction ot the step algorithm
        self.TV_autofocus_friction = 0.7
        # Shat to focus, can be either 'object' or 'probe'
        self.TV_autofocus_what = "object"
        # only run every run_every iterations
        self.TV_autofocus_run_every = 3
        # minimum distance, set to None for no limit
        self.TV_autofocus_min_z = None
        # maximum distance, set to None for no limit
        self.TV_autofocus_max_z = None
        # number of planes to examine
        self.TV_autofocus_nplanes = 11

        # map a change in positions to a change in z. Experimental, do not use
        self.map_position_to_z_change = False

        # purity based Zscan
        self.purityCalibrationTarget = "z"  # aternatively wavelength

        self.purityWavelengthScanRange = 1e-9
        self.purityWavelengthScanPoints = 11
        self.purityWavelengthScanPlot = True

        self.purityZScanRange = 100e-6
        self.purityZScanPoints = 11
        self.purityZScanPlot = True

        # Shared adaptive-scan settings
        self.purityAdaptive = True
        self.purityMaxEvaluations = 50
        # random seed every purity candidate starts from, so candidates differ only
        # in the calibrated value; None leaves the random state as it is
        self.puritySeed = 0

        # z-specific adaptive settings
        self.purityZInitialStep = 200e-6
        self.purityZStepGrowth = 1.5
        self.purityZStepShrink = 0.5
        self.purityZMinStep = 20e-6
        self.purityZPurityTolerance = 1e-5

        # wavelength-specific adaptive settings
        self.purityWavelengthInitialStep = 0.1e-9
        self.purityWavelengthStepGrowth = 1.5
        self.purityWavelengthStepShrink = 0.5
        self.purityWavelengthMinStep = 0.01e-9
        self.purityWavelengthPurityTolerance = 1e-5

        # Default values of all OPR parameters
        # Index of the incoherent probe modes that are linked in a subspace.
        self.OPR_modes = np.array([0])
        # Size of the subspace which is used for the truncated SVD
        self.OPR_subspace = 4
        # Feedback parameter of the OPR modes. The higher the more the probes are allowed
        # to evolve freely. Value range: [0, 1]
        self.OPR_alpha = 0.05
        # Every x iterations the tv constraint is used
        # CURRENTLY not implementd
        self.OPR_tv_freq = 5
        # feedback parameter for the tv constraint
        # CURRENTLY not implementd
        self.OPR_tv = False
        # truncated SVD to chose, either standard numpy svd or randomized tsvd, which
        # saves some computational time
        #   "numpy"      - full SVD, exact, slowest and most memory hungry
        #   "gram"       - rank-k truncation via the (nFrames x nFrames) Gram
        #                  matrix. Same subspace, ~1.8x faster on 4-5x less peak
        #                  memory. The memory saving is the point: it is what
        #                  keeps a large OPR run inside a 32 GB card.
        #   "randomized" - randomized SVD (PtyLab.utils.fsvd.rsvd)
        # Set to "numpy" to reproduce pre-0.3.0 output exactly.
        self.OPR_tsvd_type = "gram"  # numpy, gram or randomized
        # Switch to orthogonolize all incoherent probe modes
        self.OPR_orthogonalize_modes = True
        # Use the batched Gram-matrix form of orthogonalizeIncoherentModes
        # (1.8-4.1x faster). Reproduces the mode powers and the spanned subspace;
        # individual mode vectors may differ from LAPACK's arbitrary choice when
        # two modes carry near-equal power, which measures at 3.1e-05 relative
        # after 30 iterations -- three orders below the algorithm's own
        # sensitivity to its inputs. See PR #96 for the derivation.
        self.OPR_fast_orthogonalization = True
        # If set True only slowly changing probes are allowed
        self.OPR_neighbor_constraint = False

    @property
    def propagator(self):
        """Alias for propagatorType."""
        return self.propagatorType

    @propagator.setter
    def propagator(self, value):
        """Alias for propagatorType."""
        self.propagatorType = value

    # Deprecated: no engine reads them. Kept so old scripts still run.
    TV_autofocus_aleph = _deprecated_param("TV_autofocus_aleph")
    adaptiveMomentumAcceleration = _deprecated_param("adaptiveMomentumAcceleration")
    OPRP = _deprecated_param(
        "OPRP", "Use the `OPR` engine for a probe that varies across the scan."
    )
    SHG_probe = _deprecated_param("SHG_probe")

    @property
    def gpuSwitch(self):
        """
        Run the classic engines on the GPU with CuPy.

        Defaults to `True` when CuPy finds a CUDA GPU, otherwise `False`.
        `GradientEngine` ignores it and uses `engine.device`.

        Raises:
            AttributeError: If set to `True` while CuPy or a usable GPU is
                missing.
        """
        return self._gpuSwitch

    @gpuSwitch.setter
    def gpuSwitch(self, value: bool):
        """Set the GPU switch state with appropriate checks."""
        if value:
            if _check_gpu_availability():
                # if gpuSwitch set to True and GPU is available, either nothing or
                # set again to True if False
                self._gpuSwitch = value
            else:
                msg = "cuda/cupy unavailable or incompatible, cannot set `self.gpuSwitch = True`"
                raise AttributeError(msg)
        else:
            if _check_gpu_availability():
                logger.warning(
                    "Disabling GPU switch. If this is unwanted, please set `self.gpuSwitch = True`"
                )
            else:
                # gpuSwitch is already False and GPU is not available, nothing to do
                pass
            self._gpuSwitch = value
