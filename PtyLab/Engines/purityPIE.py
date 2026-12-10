import numpy as np
from matplotlib import pyplot as plt

try:
    import cupy as cp
except ImportError:
    # print("Cupy not available, will not be able to run GPU based computation")
    # Still define the name, we'll take care of it later but in this way it's still possible
    # to see that gPIE exists for example.
    cp = None

import logging
from copy import deepcopy

import tqdm

from PtyLab.Engines.mPIE import mPIE

# from PtyLab.Engines.BaseEngine import BaseEngine
from PtyLab.ExperimentalData.ExperimentalData import ExperimentalData
from PtyLab.Monitor.Monitor import DummyMonitor, Monitor
from PtyLab.Monitor.Plots import _LiveFigure, is_inline
from PtyLab.Params.Params import Params

# PtyLab imports
from PtyLab.Reconstruction.Reconstruction import Reconstruction
from PtyLab.utils.gpuUtils import asNumpyArray


# Engine settings and their defaults. They used to live in `Params`; a value an
# old script still sets there is copied onto the engine at creation.
PURITY_DEFAULTS = {
    "purityCalibrationTarget": "z",
    "purityAdaptive": True,
    "purityMaxEvaluations": 50,
    "puritySeed": 0,
    # fixed grid
    "purityZScanRange": 100e-6,
    "purityZScanPoints": 11,
    "purityWavelengthScanRange": 1e-9,
    "purityWavelengthScanPoints": 11,
    # adaptive search, z
    "purityZInitialStep": 200e-6,
    "purityZStepGrowth": 1.5,
    "purityZStepShrink": 0.5,
    "purityZMinStep": 20e-6,
    "purityZPurityTolerance": 1e-5,
    # adaptive search, wavelength
    "purityWavelengthInitialStep": 0.1e-9,
    "purityWavelengthStepGrowth": 1.5,
    "purityWavelengthStepShrink": 0.5,
    "purityWavelengthMinStep": 0.01e-9,
    "purityWavelengthPurityTolerance": 1e-5,
}


def _resolutionInterval(values, purities):
    """Interval the purity maximum is known to within, from the evaluated points.

    The scan only brackets the optimum to halfway towards the neighbouring
    evaluated values on each side; no curve shape is assumed. At the edge of the
    scanned range the interval stays open on the outer side.

    Args:
        values (array_like): Evaluated parameter values, in any order.
        purities (array_like): Probe purity of each value.

    Returns:
        tuple: `(best, lower, upper, at_edge)` with `best` the value of maximum
            purity and `at_edge` True if it is the smallest or largest value.
    """
    values = np.asarray(values, dtype=float)
    purities = np.asarray(purities, dtype=float)
    order = np.argsort(values)
    sorted_values = values[order]
    # position of the maximum among the sorted values
    k = int(np.where(order == np.argmax(purities))[0][0])
    best = sorted_values[k]
    lower = 0.5 * (sorted_values[k - 1] + best) if k > 0 else best
    upper = 0.5 * (sorted_values[k + 1] + best) if k < len(values) - 1 else best
    return best, lower, upper, k in (0, len(values) - 1)


class _PurityScanLivePlot(_LiveFigure):
    """Probe purity and reconstruction error vs the scanned parameter, redrawn live.

    Replaces the monitor's parameter-history window during a purity scan: that
    window plots against iterations, but every candidate is a fresh `mPIE` run
    of the same length, so all candidates would share one x value.
    """

    def __init__(self, xlabel, scale, unit, figNum=4):
        self.figNum = figNum
        self.figure = None
        self.xlabel = xlabel
        # metres -> display unit (mm for z, nm for wavelength)
        self.scale = scale
        self.unit = unit

    def draw(self, values, purities, errors, initial_value, final=False):
        """Redraw with every candidate evaluated so far.

        The final draw, after the scan, also shades the scan resolution around
        the purity maximum (see `_resolutionInterval`).

        Args:
            values (list[float]): Evaluated parameter values in metres, in
                evaluation order.
            purities (list[float]): Probe purity of each candidate.
            errors (list[float]): Final reconstruction error of each candidate.
            initial_value (float): Initial guess in metres.
            final (bool, optional): Whether the scan has finished. Default False.
        """
        fig = self.figure
        if fig is None:
            # interactive mode only matters for GUI windows
            if not is_inline():
                plt.ion()
            fig = plt.figure(num=self.figNum, clear=True)
            fig.set_size_inches(6.5, 4, forward=True)
            self._attach_figure(fig)
        else:
            fig.clf()

        x = self.scale * np.asarray(values)
        purities = np.asarray(purities)
        errors = np.asarray(errors)
        # the adaptive scan jumps back and forth, so connect the points along
        # the parameter axis rather than in evaluation order
        order = np.argsort(x)
        best = np.argmax(purities)

        ax = fig.add_subplot()
        ax.plot(x[order], purities[order], "o-", color="C0", label="probe purity")
        ax.plot(
            x[-1],
            purities[-1],
            "o",
            color="C3",
            ms=10,
            mfc="none",
            label="latest candidate",
        )
        ax.plot(
            x[best],
            purities[best],
            "*",
            color="C2",
            ms=14,
            label="best" if final else "best so far",
        )
        ax.axvline(
            self.scale * initial_value, ls=":", color="0.5", label="initial guess"
        )
        if final:
            _, lower, upper, _ = _resolutionInterval(x, purities)
            ax.axvspan(
                lower,
                upper,
                alpha=0.15,
                color="C2",
                label=f"scan resolution: {lower:.4g} to {upper:.4g} {self.unit}",
            )
        ax.set_xlabel(self.xlabel)
        ax.set_ylabel("probe purity")
        ax.ticklabel_format(axis="x", useOffset=False)
        ax.grid(True, alpha=0.3)

        ax_error = ax.twinx()
        ax_error.plot(
            x[order],
            errors[order],
            "s--",
            color="C1",
            ms=4,
            label="reconstruction error",
        )
        ax_error.set_ylabel("reconstruction error")

        handles, labels = ax.get_legend_handles_labels()
        error_handles, error_labels = ax_error.get_legend_handles_labels()
        ax.legend(
            handles + error_handles, labels + error_labels, fontsize="small", loc="best"
        )
        if final:
            ax.set_title(
                f"purity scan finished: best {x[best]:.4g} {self.unit} "
                f"({len(x)} candidates)"
            )
        else:
            ax.set_title(f"purity scan: {len(x)} candidates")
        fig.tight_layout()
        self.drawNow()


class purityPIE(mPIE):
    r"""
    Purity-based axial-distance and wavelength self-calibration for
    ptychographic reconstruction.

    `purityPIE` extends `mPIE` by estimating either the sample-to-detector
    axial distance or the illumination wavelength from the reconstructed
    probe purity.[^liu2025]

    In mixed-state ptychography, the measured diffraction intensity at scan
    position $j$ is modeled as an incoherent sum over multiple probe modes:

    $$
    I_j(\mathbf{q}) = \sum_m \left| \mathcal{F}\left[P_m(\mathbf{r}) O(\mathbf{r}-\mathbf{r}_j)\right] \right|^2
    $$

    where $P_m$ denotes probe mode $m$, $O$ is the object transmission
    function, and $\mathcal{F}$ denotes propagation to the detector plane.

    The mutual intensity of the reconstructed probe is

    $$
    J(\mathbf{r}_1,\mathbf{r}_2) = \sum_m P_m^*(\mathbf{r}_1)P_m(\mathbf{r}_2)
    $$

    and can be decomposed into orthonormal coherent modes as

    $$
    J(\mathbf{r}_1,\mathbf{r}_2) = \sum_m \lambda_m \phi_m^*(\mathbf{r}_1)\phi_m(\mathbf{r}_2)
    $$

    where $\lambda_m$ represents the power contribution of the corresponding
    orthonormal mode.

    The probe purity is defined as

    $$
    \mu = \frac{\sqrt{\sum_m \lambda_m^2}}{\sum_m \lambda_m}
    $$
    with $\mu \in [0,1]$.

    An incorrect axial distance or illumination wavelength introduces a
    mismatch in the diffraction geometry connecting the object and detector
    planes. This mismatch can produce geometric deformation and resolution
    degradation in the reconstructed object and probe and is reflected by a
    reduction in the reconstructed probe purity.

    The calibrated parameter is therefore obtained by maximizing the
    reconstructed probe purity.

    For each candidate value, `purityPIE` creates an independent
    reconstruction with the corresponding geometry, performs an `mPIE`
    reconstruction, orthogonalizes the reconstructed probe modes, and
    evaluates the resulting probe purity. The candidate yielding the highest
    purity is retained as the calibrated reconstruction.

    Two calibration targets are supported:

    - Axial-distance calibration: optimizes the sample-to-detector
    distance `z`.

    - Wavelength calibration: optimizes the illumination wavelength
    `λ`.

    The calibration target is selected through
    `purityCalibrationTarget`, which can be set to `"z"` or
    `"wavelength"`.

    For either calibration target, two search strategies are available:

    - Fixed-grid search: evaluates uniformly spaced candidate values over
    a predefined range. Axial-distance scans are controlled by
    `purityZScanRange` and `purityZScanPoints`, while
    wavelength scans are controlled by `purityWavelengthScanRange`
    and `purityWavelengthScanPoints`.

    - Adaptive search: starts from the current parameter estimate,
    determines the direction of increasing probe purity, expands the search
    step while the purity continues to improve, and then refines the search
    around the best candidate using progressively smaller steps. Adaptive
    search is enabled with `purityAdaptive = True`.

    Purity-based calibration requires at least two reconstructed probe modes,
    i.e. `reconstruction.npsm >= 2`.

    [^liu2025]: C. Liu, W. Eschen, D. S. Penagos Molina,
            L. Licht, M. Abdelaal, and J. Rothhardt,
            "Purity-based self-calibration in ptychography,"
            Opt. Lett. 50, 1581-1584 (2025).
            https://doi.org/10.1364/OL.543865

    See Also:
        `mPIE`
            Momentum-accelerated reconstruction engine used for each
            candidate calibration value.
    """

    # scan settings, set by initializePurityParams from PURITY_DEFAULTS
    purityCalibrationTarget: str
    purityAdaptive: bool
    purityMaxEvaluations: int
    puritySeed: int | None
    purityZScanRange: float
    purityZScanPoints: int
    purityWavelengthScanRange: float
    purityWavelengthScanPoints: int
    purityZInitialStep: float
    purityZStepGrowth: float
    purityZStepShrink: float
    purityZMinStep: float
    purityZPurityTolerance: float
    purityWavelengthInitialStep: float
    purityWavelengthStepGrowth: float
    purityWavelengthStepShrink: float
    purityWavelengthMinStep: float
    purityWavelengthPurityTolerance: float

    def __init__(
        self,
        reconstruction: Reconstruction,
        experimentalData: ExperimentalData,
        params: Params,
        monitor: Monitor,
    ):
        super().__init__(
            reconstruction,
            experimentalData,
            params,
            monitor,
        )

        self.logger = logging.getLogger("purityPIE")
        self.logger.info("Successfully created purityPIE engine")
        self.logger.info(
            "Wavelength attribute: %s",
            self.reconstruction.wavelength,
        )

        self.name = "purityPIE"
        self.initializePurityParams()

        # showReconstruction writes its verboseLevel = "high" summary through
        # self.pbar.write; purityPIE has no iteration bar of its own, so use
        # tqdm's class-level write, which prints without breaking other bars
        self.pbar = tqdm.tqdm

        # live purity-vs-parameter plot, set up by reconstruct()
        self._scanPlot = None

    def initializePurityParams(self):
        r"""
        Set the purity calibration settings to their defaults.

        A value still set on `params` (the old place) is copied over, and
        `params` warns about it. Set them on the engine instead:
        `engine.purityCalibrationTarget = "wavelength"`.

        | Setting | Default | Meaning |
        |---------|---------|---------|
        | `purityCalibrationTarget` | `"z"` | `"z"` for $z_o$, `"wavelength"` for $\lambda$ |
        | `purityAdaptive` | `True` | Adaptive search instead of a fixed grid |
        | `purityMaxEvaluations` | `50` | Most candidate reconstructions |
        | `puritySeed` | `0` | Seed every candidate starts from; `None` leaves the random state alone |

        Fixed grid (`purityAdaptive = False`): `purityZScanPoints` values in
        $z_o \in [z_{o,0} - R,\, z_{o,0} + R]$ around the initial $z_{o,0}$,
        with $R$ = `purityZScanRange`.

        | z setting | Wavelength setting | Default (z / wavelength) |
        |-----------|--------------------|--------------------------|
        | `purityZScanRange` | `purityWavelengthScanRange` | `100e-6` / `1e-9` |
        | `purityZScanPoints` | `purityWavelengthScanPoints` | `11` / `11` |

        Adaptive search: the step $\Delta$ grows ($\Delta \leftarrow g\,\Delta$)
        while $\mu$ rises and shrinks ($\Delta \leftarrow s\,\Delta$) around the
        best candidate, until it falls below the minimum step, the gain in
        $\mu$ falls below the tolerance, or `purityMaxEvaluations` is reached.

        | z setting | Wavelength setting | Default (z / wavelength) | Symbol |
        |-----------|--------------------|--------------------------|--------|
        | `purityZInitialStep` | `purityWavelengthInitialStep` | `200e-6` / `0.1e-9` | first $\Delta$ |
        | `purityZStepGrowth` | `purityWavelengthStepGrowth` | `1.5` | $g$ |
        | `purityZStepShrink` | `purityWavelengthStepShrink` | `0.5` | $s$ |
        | `purityZMinStep` | `purityWavelengthMinStep` | `20e-6` / `0.01e-9` | smallest $\Delta$ |
        | `purityZPurityTolerance` | `purityWavelengthPurityTolerance` | `1e-5` | smallest useful gain in $\mu$ |
        """
        # vars() reads what the user set on params without a second warning
        stored = vars(self.params)
        for name, default in PURITY_DEFAULTS.items():
            setattr(self, name, stored.get("_" + name, default))

    def reconstruct(
        self,
        experimentalData=None,
        reconstruction=None,
    ):
        """
        Run purity-based self-calibration.

        The reconstruction first prepares the current object, probe, geometry,
        constraints, and optional GPU state using the standard `mPIE` setup.

        Each candidate parameter value is evaluated using an independent `mPIE`
        reconstruction. The reconstructed probe modes are orthogonalized, the
        corresponding probe purity is evaluated, and the candidate yielding the
        highest purity is retained.

        After calibration, the reconstruction state corresponding to the optimal
        candidate is restored to the original `Reconstruction` object.

        With the matplotlib `Monitor`, purity and reconstruction error vs the
        calibrated parameter are plotted live during the scan, and the final plot
        shades the scan resolution around the maximum. A warning is logged if the
        maximum lies at the edge of the scanned range.

        Args:
            experimentalData (ExperimentalData, optional):
                Experimental dataset to use for calibration. If provided, it
                replaces the dataset currently attached to the engine.

            reconstruction (Reconstruction, optional):
                Reconstruction state to calibrate. If provided, it replaces the
                reconstruction currently attached to the engine.

        Returns:
            tuple:
                `(best_value, best_purity)`, where `best_value` is the calibrated
                axial distance in meters for `purityCalibrationTarget = "z"` or the
                calibrated wavelength in meters for
                `purityCalibrationTarget = "wavelength"`, and `best_purity` is the
                corresponding reconstructed probe purity.

        Raises:
            ValueError:
                If `purityCalibrationTarget` is neither `"z"` nor
                `"wavelength"`.
        """

        self.changeExperimentalData(experimentalData)
        self.changeOptimizable(reconstruction)

        hidden_history = self._setupScanMonitor()

        self._prepareReconstruction()

        # Reset momentum buffers after preparation
        self.reconstruction.objectBuffer = self.reconstruction.object.copy()

        self.reconstruction.probeBuffer = self.reconstruction.probe.copy()

        target = self.purityCalibrationTarget.lower()

        # ------------------------------------------------------------------
        # Axial-distance calibration
        # ------------------------------------------------------------------

        if target == "z":
            if self.purityAdaptive:
                best_value, best_purity = self.adaptivePurityZScan()
            else:
                best_value, best_purity = self.purityZScan()

        # ------------------------------------------------------------------
        # Wavelength calibration
        # ------------------------------------------------------------------

        elif target == "wavelength":
            if self.purityAdaptive:
                best_value, best_purity = self.adaptivePurityWavelengthScan()
            else:
                best_value, best_purity = self.purityWavelengthScan()

        # ------------------------------------------------------------------
        # Unsupported target
        # ------------------------------------------------------------------

        else:
            raise ValueError(
                "Unsupported purity calibration target: "
                f"{self.purityCalibrationTarget!r}. "
                "Supported targets are 'z' and 'wavelength'."
            )

        self._finishScan(target)

        # ------------------------------------------------------------------
        # Return reconstruction data to CPU
        # ------------------------------------------------------------------

        if self.params.gpuFlag:
            self.logger.info("switch to cpu")
            self._move_data_to_cpu()
            self.params.gpuFlag = 0

        # give the parameter-history window back to later engines, e.g. an mPIE
        # run that continues from the calibrated state
        if hidden_history is not None:
            self.monitor.showParameterHistory = hidden_history

        return best_value, best_purity

    def _createCandidateReconstruction(
        self,
        target,
        value,
    ):
        """
        Create an independent reconstruction for one calibration candidate.

        The requested calibration parameter is applied to a deep copy of the
        experimental data before a new `Reconstruction` object is created.
        Relevant reconstruction settings and initial object/probe definitions are
        then copied from the current reconstruction.

        Args:
            target (str):
                Calibration target. Supported values are `"z"` and `"wavelength"`.

            value (float):
                Candidate axial distance or wavelength in meters.

        Returns:
            tuple:
                `(candidate_data, candidate_reconstruction, candidate_params)`,
                containing the copied experimental data, newly initialized
                reconstruction, and copied parameter set for the candidate.

        Raises:
            ValueError:
                If `target` is neither `"z"` nor `"wavelength"`.
        """

        candidate_data = deepcopy(self.experimentalData)

        candidate_params = deepcopy(self.params)

        # --------------------------------------------------------------
        # Set candidate parameter before creating Reconstruction
        # --------------------------------------------------------------

        if target == "z":
            candidate_data.zo = value

        elif target == "wavelength":
            candidate_data.wavelength = value

            if self.reconstruction.nlambda == 1:
                candidate_data.spectralDensity = np.atleast_1d(value)
        else:
            raise ValueError(f"Unsupported purity calibration target: {target!r}")

        # Fresh geometry for this candidate
        candidate_reconstruction = Reconstruction(
            candidate_data,
            candidate_params,
        )

        # --------------------------------------------------------------
        # Copy reconstruction settings
        # --------------------------------------------------------------

        candidate_reconstruction.npsm = self.reconstruction.npsm

        candidate_reconstruction.nosm = self.reconstruction.nosm

        candidate_reconstruction.nlambda = self.reconstruction.nlambda

        candidate_reconstruction.nslice = self.reconstruction.nslice

        candidate_reconstruction.initialProbe = self.reconstruction.initialProbe

        candidate_reconstruction.initialObject = self.reconstruction.initialObject

        if hasattr(
            self.reconstruction,
            "initialProbe_filename",
        ):
            candidate_reconstruction.initialProbe_filename = (
                self.reconstruction.initialProbe_filename
            )

        if hasattr(
            self.reconstruction,
            "initialObject_filename",
        ):
            candidate_reconstruction.initialObject_filename = (
                self.reconstruction.initialObject_filename
            )

        candidate_reconstruction.initializeObjectProbe()

        return (
            candidate_data,
            candidate_reconstruction,
            candidate_params,
        )

    def _evaluatePurityAtZ(self, z):
        return self._evaluatePurityAtParameter(
            "z",
            z,
        )

    def _evaluatePurityAtWavelength(
        self,
        wavelength,
    ):
        return self._evaluatePurityAtParameter(
            "wavelength",
            wavelength,
        )

    def _evaluatePurityAtParameter(
        self,
        target,
        value,
    ):
        """
        Evaluate probe purity for one calibration candidate.

        An independent candidate reconstruction is created for the specified
        axial distance or wavelength and reconstructed using `mPIE`. The resulting
        probe modes are orthogonalized before the reconstructed probe purity is
        evaluated.

        Args:
            target (str):
                Calibration target. Supported values are `"z"` and `"wavelength"`.

            value (float):
                Candidate axial distance or wavelength in meters.

        Returns:
            tuple:
                `(purity, candidate_reconstruction)`, where `purity` is the
                reconstructed probe purity and `candidate_reconstruction` contains
                the reconstruction state obtained for the candidate.
        """

        # every candidate starts from the same random state (initial-guess noise,
        # shuffled scan order, mPIE's random momentum steps), so differences in
        # purity come from the candidate value; the caller's state is restored
        seed = self.puritySeed
        random_state = np.random.get_state() if seed is not None else None
        if seed is not None:
            np.random.seed(seed)

        try:
            (
                candidate_data,
                candidate_reconstruction,
                candidate_params,
            ) = self._createCandidateReconstruction(
                target,
                value,
            )

            candidate_monitor = DummyMonitor()

            candidate_engine = mPIE(
                candidate_reconstruction,
                candidate_data,
                candidate_params,
                candidate_monitor,
            )

            candidate_engine.numIterations = self.numIterations

            candidate_engine.betaProbe = self.betaProbe

            candidate_engine.betaObject = self.betaObject

            candidate_engine.alphaProbe = self.alphaProbe

            candidate_engine.alphaObject = self.alphaObject

            candidate_engine.feedbackM = self.feedbackM

            candidate_engine.frictionM = self.frictionM

            candidate_engine.reconstruct()

            candidate_engine.orthogonalization()
        finally:
            if random_state is not None:
                np.random.set_state(random_state)

        purity = float(
            np.asarray(asNumpyArray(candidate_reconstruction.purityProbe)).squeeze()
        )

        return (
            purity,
            candidate_reconstruction,
        )

    def _finishScan(self, target):
        """
        Check the scan result and draw the final purity-scan plot.

        Stores the scanned values, purities and errors in
        `reconstruction.extraResults["purityScan"]`, which
        `Reconstruction.saveResults()` writes to the HDF5 file. Logs a warning if the purity maximum lies at the edge of
        the scanned range, since the optimum may then lie outside it.

        Args:
            target (str): Calibration target, `"z"` or `"wavelength"`.
        """
        if target == "z":
            values, purities, errors = (
                self.purityZValues,
                self.purityZMetrics,
                self.purityZErrors,
            )
            scale, unit = 1e3, "mm"
        else:
            values, purities, errors = (
                self.purityWavelengthValues,
                self.purityWavelengthMetrics,
                self.purityWavelengthErrors,
            )
            scale, unit = 1e9, "nm"

        # saveResults() writes this as a "purityScan" group in the HDF5 file, next
        # to the calibrated object and probe
        self.reconstruction.extraResults["purityScan"] = {
            "target": target,
            "units": "values in m",
            "values": np.asarray(values, dtype=float),
            "purity": np.asarray(purities, dtype=float),
            "error": np.asarray(errors, dtype=float),
        }

        best, _, _, at_edge = _resolutionInterval(values, purities)
        if at_edge:
            self.logger.warning(
                "The purity maximum lies at the edge of the scanned range "
                f"({target} = {scale * best:.4g} {unit}); the optimum may lie "
                "outside it. Extend the scan range or move the initial guess."
            )

        if self._scanPlot is not None and self._scanValues:
            self._scanPlot.draw(
                self._scanValues,
                self._scanPurities,
                self._scanErrors,
                self._scanInitial,
                final=True,
            )

    def _setupScanMonitor(self):
        """
        Set up the monitor for a new scan.

        Clears the per-candidate values, purities and errors collected during
        the scan. For the matplotlib `Monitor`, its parameter-history window is
        switched off for the scan and replaced by a `_PurityScanLivePlot`. Other
        monitors are left unchanged and get no live plot.

        Returns:
            bool or None:
                The monitor's previous `showParameterHistory` setting, to restore
                after the scan, or `None` if the monitor was not changed.
        """
        self._scanValues, self._scanPurities, self._scanErrors = [], [], []
        self._scanPlot = None

        if not isinstance(self.monitor, Monitor):
            return None

        target = self.purityCalibrationTarget.lower()
        if target == "z":
            self._scanInitial = self.reconstruction.zo
            self._scanPlot = _PurityScanLivePlot("z (mm)", 1e3, "mm")
        else:
            self._scanInitial = float(np.squeeze(self.reconstruction.wavelength))
            self._scanPlot = _PurityScanLivePlot("wavelength (nm)", 1e9, "nm")

        hidden_history = self.monitor.showParameterHistory
        self.monitor.showParameterHistory = False
        # a window left over from an earlier engine would keep recording
        self.monitor.parameterHistoryMonitor = None
        # saved with the other monitor windows by
        # reconstruction.saveResults(..., snapshot=monitor)
        self.monitor.extraFigures["purity_scan"] = self._scanPlot
        return hidden_history

    def _showCandidate(self, candidate_reconstruction, purity):
        """
        Show one evaluated candidate in the main monitor.

        The candidate's calibrated parameter, object, probe, purity, error and
        detector intensities are copied to the main reconstruction, which is what
        `showReconstruction()` displays. The scans restore the best candidate
        afterwards, so this only affects what is shown during the scan.

        Args:
            candidate_reconstruction (Reconstruction):
                Reconstruction state returned by `_evaluatePurityAtParameter()`.
            purity (float):
                Reconstructed probe purity of the candidate.
        """
        target = self.purityCalibrationTarget.lower()

        if target == "z":
            self.reconstruction.zo = candidate_reconstruction.zo
        else:
            self.reconstruction.wavelength = candidate_reconstruction.wavelength
            self.reconstruction.dxp = candidate_reconstruction.dxp

        self.reconstruction.object = asNumpyArray(
            candidate_reconstruction.object
        ).copy()

        self.reconstruction.probe = asNumpyArray(candidate_reconstruction.probe).copy()

        self.reconstruction.purityProbe = purity

        if hasattr(candidate_reconstruction, "error"):
            self.reconstruction.error = np.asarray(
                asNumpyArray(candidate_reconstruction.error)
            ).copy()

        # read by showReconstruction for monitor.verboseLevel = "high"; the main
        # reconstruction never runs a forward model of its own
        for name in ("Iestimated", "Imeasured"):
            if hasattr(candidate_reconstruction, name):
                setattr(
                    self.reconstruction, name, getattr(candidate_reconstruction, name)
                )

        self.showReconstruction(
            self.numIterations - 1,
            force=True,
        )

        if self._scanPlot is not None:
            target = self.purityCalibrationTarget.lower()
            value = (
                candidate_reconstruction.zo
                if target == "z"
                else candidate_reconstruction.wavelength
            )
            self._scanValues.append(float(np.squeeze(value)))
            self._scanPurities.append(purity)
            self._scanErrors.append(
                float(
                    np.asarray(asNumpyArray(candidate_reconstruction.error)).reshape(
                        -1
                    )[-1]
                )
            )
            self._scanPlot.draw(
                self._scanValues,
                self._scanPurities,
                self._scanErrors,
                self._scanInitial,
            )

    def purityZScan(self):
        """
        Perform a fixed-grid purity-based axial calibration.

        The scan evaluates a uniformly spaced set of candidate sample-to-detector
        distances centered on the current value `reconstruction.zo`. The scan range
        and number of candidate positions are defined by
        `purityZScanRange` and `purityZScanPoints`.

        Each candidate distance is evaluated using an independent `mPIE`
        reconstruction. The reconstructed probe modes are orthogonalized, and the
        candidate yielding the highest probe purity is retained as the calibrated
        axial distance.

        The reconstruction error for each candidate is recorded together with the
        purity metric. After the scan, the reconstruction state corresponding to
        the highest-purity candidate is restored to the original `Reconstruction`
        object.

        The evaluated distances, purity values, and reconstruction errors are stored
        in `purityZValues`, `purityZMetrics`, and `purityZErrors`, respectively.

        Returns:
            tuple:
                `(best_z, best_purity)`, where `best_z` is the calibrated
                sample-to-detector distance in meters and `best_purity` is the
                corresponding reconstructed probe purity.

        Raises:
            ValueError:
                If fewer than two probe modes are reconstructed
                (`reconstruction.npsm < 2`).

            RuntimeError:
                If no valid candidate reconstruction produces a purity value.
        """

        if self.reconstruction.npsm < 2:
            raise ValueError(
                "Purity-based z scanning requires at least two probe modes "
                "(reconstruction.npsm >= 2)."
            )

        # ------------------------------------------------------------------
        # Scan grid
        # ------------------------------------------------------------------

        z0 = self.reconstruction.zo
        self.purityZInitialGuess = z0

        z_values = np.linspace(
            z0 - self.purityZScanRange,
            z0 + self.purityZScanRange,
            self.purityZScanPoints,
        )

        purity_values = []
        error_values = []

        best_purity = -np.inf
        best_z = z0
        best_state = None

        # ------------------------------------------------------------------
        # Scan information
        # ------------------------------------------------------------------

        tqdm.tqdm.write("")
        tqdm.tqdm.write("Starting purity-based z scan")
        tqdm.tqdm.write(
            f"Initial z = {z0 * 1e3:.6f} mm | "
            f"range = ±{self.purityZScanRange * 1e6:.1f} µm | "
            f"points = {len(z_values)} | "
            f"iterations/z = {self.numIterations}"
        )
        tqdm.tqdm.write("")

        # ------------------------------------------------------------------
        # Candidate-z loop
        # ------------------------------------------------------------------

        for z_index, z in enumerate(z_values):
            dz_um = (z - z0) * 1e6

            tqdm.tqdm.write(
                f"[{z_index + 1}/{len(z_values)}] "
                f"Reconstructing z = {z * 1e3:.6f} mm "
                f"(Δz = {dz_um:+.2f} µm)"
            )

            # --------------------------------------------------------------
            # Evaluate candidate
            # --------------------------------------------------------------

            purity, candidate_reconstruction = self._evaluatePurityAtZ(z)

            candidate_error = float(
                np.asarray(asNumpyArray(candidate_reconstruction.error)).reshape(-1)[-1]
            )

            purity_values.append(purity)
            error_values.append(candidate_error)

            tqdm.tqdm.write(
                f"    Probe purity = {purity:.6f} | "
                f"reconstruction error = {candidate_error:.6e}"
            )

            # --------------------------------------------------------------
            # Update main monitor with completed candidate
            # --------------------------------------------------------------

            self._showCandidate(candidate_reconstruction, purity)

            # --------------------------------------------------------------
            # Keep only the state required from the best candidate
            # --------------------------------------------------------------

            if purity > best_purity:
                best_purity = purity
                best_z = z

                best_state = {
                    "object": asNumpyArray(candidate_reconstruction.object).copy(),
                    "probe": asNumpyArray(candidate_reconstruction.probe).copy(),
                    "purityProbe": purity,
                    # object grid of this candidate; see restore below
                    "No": candidate_reconstruction.No,
                    "shape_O": candidate_reconstruction.shape_O,
                    "initialGuessObject": asNumpyArray(
                        candidate_reconstruction.initialGuessObject
                    ).copy(),
                }

                if hasattr(
                    candidate_reconstruction,
                    "encoder_corrected",
                ):
                    best_state["encoder_corrected"] = asNumpyArray(
                        candidate_reconstruction.encoder_corrected
                    ).copy()

                if hasattr(
                    candidate_reconstruction,
                    "objectMomentum",
                ):
                    best_state["objectMomentum"] = asNumpyArray(
                        candidate_reconstruction.objectMomentum
                    ).copy()

                if hasattr(
                    candidate_reconstruction,
                    "probeMomentum",
                ):
                    best_state["probeMomentum"] = asNumpyArray(
                        candidate_reconstruction.probeMomentum
                    ).copy()

                if hasattr(
                    candidate_reconstruction,
                    "objectBuffer",
                ):
                    best_state["objectBuffer"] = asNumpyArray(
                        candidate_reconstruction.objectBuffer
                    ).copy()

                if hasattr(
                    candidate_reconstruction,
                    "probeBuffer",
                ):
                    best_state["probeBuffer"] = asNumpyArray(
                        candidate_reconstruction.probeBuffer
                    ).copy()

                if hasattr(
                    candidate_reconstruction,
                    "error",
                ):
                    best_state["error"] = np.asarray(
                        asNumpyArray(candidate_reconstruction.error)
                    ).copy()

                tqdm.tqdm.write(
                    f"    NEW BEST: z = {best_z * 1e3:.6f} mm, "
                    f"purity = {best_purity:.6f}"
                )

            tqdm.tqdm.write("")

        # ------------------------------------------------------------------
        # Safety check
        # ------------------------------------------------------------------

        if best_state is None:
            raise RuntimeError("Purity z scan did not produce a valid purity value.")

        # ------------------------------------------------------------------
        # Restore best candidate state
        # ------------------------------------------------------------------

        self.reconstruction.zo = best_z

        # each candidate is a new Reconstruction whose object grid was sized for
        # its own z / wavelength; restore that grid with the object, or positions
        # are centred for a different No and later engines size their momentum
        # arrays from the old initialGuessObject
        self.reconstruction.No = best_state["No"]
        self.reconstruction.shape_O = best_state["shape_O"]
        self.reconstruction.initialGuessObject = best_state["initialGuessObject"]
        self.reconstruction.object = best_state["object"]

        self.reconstruction.probe = best_state["probe"]

        self.reconstruction.purityProbe = best_state["purityProbe"]

        if "encoder_corrected" in best_state:
            self.reconstruction.encoder_corrected = best_state["encoder_corrected"]

        if "objectMomentum" in best_state:
            self.reconstruction.objectMomentum = best_state["objectMomentum"]

        if "probeMomentum" in best_state:
            self.reconstruction.probeMomentum = best_state["probeMomentum"]

        if "objectBuffer" in best_state:
            self.reconstruction.objectBuffer = best_state["objectBuffer"]

        if "probeBuffer" in best_state:
            self.reconstruction.probeBuffer = best_state["probeBuffer"]

        if "error" in best_state:
            self.reconstruction.error = best_state["error"]

        # ------------------------------------------------------------------
        # Store scan results
        # ------------------------------------------------------------------

        self.purityZValues = np.asarray(z_values)

        self.purityZMetrics = np.asarray(purity_values)

        self.purityZErrors = np.asarray(error_values)

        self.purityBestZ = best_z
        self.purityBestValue = best_purity

        # Final monitor update
        self.showReconstruction(
            self.numIterations - 1,
            force=True,
        )

        # ------------------------------------------------------------------
        # Summary
        # ------------------------------------------------------------------

        tqdm.tqdm.write("=" * 60)
        tqdm.tqdm.write("Purity-based z scan finished")

        tqdm.tqdm.write(f"Best z      = {best_z * 1e3:.6f} mm")

        tqdm.tqdm.write(f"Best Δz     = {(best_z - z0) * 1e6:+.2f} µm")

        tqdm.tqdm.write(f"Best purity = {best_purity:.6f}")

        tqdm.tqdm.write("=" * 60)

        return best_z, best_purity

    def adaptivePurityZScan(self):
        r"""
        Perform an adaptive purity-based axial calibration.

        The search starts from the current sample-to-detector distance
        `reconstruction.zo` and evaluates the initial position together with two
        neighboring candidates separated by `purityZInitialStep`.

        If the reconstructed probe purity increases toward either side, the search
        continues in that direction while progressively increasing the step size
        according to

        $$
        \Delta z_{k+1} = g\,\Delta z_k
        $$

        where `g = purityZStepGrowth`.

        Once the purity no longer improves significantly, the search switches to a
        local refinement around the best candidate. The step size is progressively
        reduced according to

        $$
        \Delta z_{k+1} = s\,\Delta z_k
        $$

        where `s = purityZStepShrink`.

        Refinement continues until the step size falls below
        `purityZMinStep` or the maximum number of candidate evaluations
        defined by `purityMaxEvaluations` is reached. Previously evaluated
        axial positions are cached and reused.

        Each candidate distance is evaluated using an independent `mPIE`
        reconstruction. The candidate yielding the highest reconstructed probe
        purity is retained, and its reconstruction state is restored to the original
        `Reconstruction` object.

        The evaluated distances, purity values, and reconstruction errors are stored
        in `purityZValues`, `purityZMetrics`, and `purityZErrors`, respectively.

        Returns:
            tuple:
                `(best_z, best_purity)`, where `best_z` is the calibrated
                sample-to-detector distance in meters and `best_purity` is the
                corresponding reconstructed probe purity.

        Raises:
            ValueError:
                If fewer than two probe modes are reconstructed
                (`reconstruction.npsm < 2`).

            RuntimeError:
                If no valid candidate reconstruction produces a purity value.
        """
        if self.reconstruction.npsm < 2:
            raise ValueError(
                "Purity-based z scanning requires at least two probe modes "
                "(reconstruction.npsm >= 2)."
            )

        z0 = self.reconstruction.zo
        self.purityZInitialGuess = z0

        step = self.purityZInitialStep
        growth = self.purityZStepGrowth
        shrink = self.purityZStepShrink
        min_step = self.purityZMinStep
        purity_tol = self.purityZPurityTolerance
        max_evaluations = self.purityMaxEvaluations

        evaluated = {}

        best_z = None
        best_purity = -np.inf
        best_state = None

        z_history = []
        purity_history = []
        error_history = []

        def evaluate(z):
            nonlocal best_z
            nonlocal best_purity
            nonlocal best_state

            # Reuse already evaluated points
            key = float(z)

            if key in evaluated:
                return evaluated[key]

            purity, candidate_reconstruction = self._evaluatePurityAtZ(z)
            candidate_error = float(
                np.asarray(asNumpyArray(candidate_reconstruction.error)).reshape(-1)[-1]
            )

            evaluated[key] = purity

            z_history.append(z)
            purity_history.append(purity)
            error_history.append(candidate_error)
            tqdm.tqdm.write(
                f"z = {z * 1e3:.6f} mm | "
                f"purity = {purity:.6f} | "
                f"error = {candidate_error:.6e}"
            )

            # show every evaluated candidate live, as the fixed-grid scan does
            self._showCandidate(candidate_reconstruction, purity)

            # Store best candidate state
            if purity > best_purity:
                best_purity = purity
                best_z = z

                best_state = {
                    "object": asNumpyArray(candidate_reconstruction.object).copy(),
                    "probe": asNumpyArray(candidate_reconstruction.probe).copy(),
                    "purityProbe": purity,
                    # object grid of this candidate; see restore below
                    "No": candidate_reconstruction.No,
                    "shape_O": candidate_reconstruction.shape_O,
                    "initialGuessObject": asNumpyArray(
                        candidate_reconstruction.initialGuessObject
                    ).copy(),
                }

                if hasattr(
                    candidate_reconstruction,
                    "encoder_corrected",
                ):
                    best_state["encoder_corrected"] = asNumpyArray(
                        candidate_reconstruction.encoder_corrected
                    ).copy()

                if hasattr(
                    candidate_reconstruction,
                    "objectMomentum",
                ):
                    best_state["objectMomentum"] = asNumpyArray(
                        candidate_reconstruction.objectMomentum
                    ).copy()

                if hasattr(
                    candidate_reconstruction,
                    "probeMomentum",
                ):
                    best_state["probeMomentum"] = asNumpyArray(
                        candidate_reconstruction.probeMomentum
                    ).copy()

                if hasattr(
                    candidate_reconstruction,
                    "objectBuffer",
                ):
                    best_state["objectBuffer"] = asNumpyArray(
                        candidate_reconstruction.objectBuffer
                    ).copy()

                if hasattr(
                    candidate_reconstruction,
                    "probeBuffer",
                ):
                    best_state["probeBuffer"] = asNumpyArray(
                        candidate_reconstruction.probeBuffer
                    ).copy()

                if hasattr(
                    candidate_reconstruction,
                    "error",
                ):
                    best_state["error"] = np.asarray(
                        asNumpyArray(candidate_reconstruction.error)
                    ).copy()

                tqdm.tqdm.write(
                    f"NEW BEST: z = {best_z * 1e3:.6f} mm | purity = {best_purity:.6f}"
                )

            return purity

        tqdm.tqdm.write("")
        tqdm.tqdm.write("Starting adaptive purity-based z scan")
        tqdm.tqdm.write(
            f"Initial z = {z0 * 1e3:.6f} mm | initial step = {step * 1e6:.1f} µm"
        )
        tqdm.tqdm.write("")

        # --------------------------------------------------------------
        # 1. Initial three-point evaluation
        # --------------------------------------------------------------

        p0 = evaluate(z0)

        z_left = z0 - step
        z_right = z0 + step

        p_left = evaluate(z_left)
        p_right = evaluate(z_right)

        evaluations = len(evaluated)

        # --------------------------------------------------------------
        # 2. Determine initial uphill direction
        # --------------------------------------------------------------

        if p_left > p0 and p_left >= p_right:
            direction = -1

        elif p_right > p0 and p_right > p_left:
            direction = +1

        else:
            direction = 0

        # --------------------------------------------------------------
        # 3. Expansion phase
        # --------------------------------------------------------------

        if direction != 0:
            current_z = z0 + direction * step
            current_purity = evaluate(current_z)

            while evaluations < max_evaluations:
                step *= growth

                next_z = current_z + direction * step
                next_purity = evaluate(next_z)

                evaluations = len(evaluated)

                improvement = next_purity - current_purity

                if improvement > purity_tol:
                    current_z = next_z
                    current_purity = next_purity
                    continue

                # Purity stopped increasing:
                # maximum should now be bracketed.
                break

        # --------------------------------------------------------------
        # 4. Refinement phase
        # --------------------------------------------------------------

        step *= shrink

        while step >= min_step and len(evaluated) < max_evaluations:
            left_z = best_z - step
            right_z = best_z + step

            # evaluate() raises best_purity as soon as it sees a better point, so
            # compare against the best from before this round
            best_before = best_purity

            left_purity = evaluate(left_z)

            if len(evaluated) >= max_evaluations:
                break

            right_purity = evaluate(right_z)

            # If neither side significantly improves the best result,
            # reduce the search step.
            if (
                left_purity <= best_before + purity_tol
                and right_purity <= best_before + purity_tol
            ):
                step *= shrink
                continue

            # A better point was found. Keep the current step and
            # continue refining around the new best position.

        # --------------------------------------------------------------
        # Safety check
        # --------------------------------------------------------------

        if best_state is None:
            raise RuntimeError("Adaptive purity z scan did not produce a valid result.")

        # --------------------------------------------------------------
        # Restore best candidate
        # --------------------------------------------------------------

        self.reconstruction.zo = best_z
        # each candidate is a new Reconstruction whose object grid was sized for
        # its own z / wavelength; restore that grid with the object, or positions
        # are centred for a different No and later engines size their momentum
        # arrays from the old initialGuessObject
        self.reconstruction.No = best_state["No"]
        self.reconstruction.shape_O = best_state["shape_O"]
        self.reconstruction.initialGuessObject = best_state["initialGuessObject"]
        self.reconstruction.object = best_state["object"]
        self.reconstruction.probe = best_state["probe"]
        self.reconstruction.purityProbe = best_state["purityProbe"]

        if "encoder_corrected" in best_state:
            self.reconstruction.encoder_corrected = best_state["encoder_corrected"]

        if "objectMomentum" in best_state:
            self.reconstruction.objectMomentum = best_state["objectMomentum"]

        if "probeMomentum" in best_state:
            self.reconstruction.probeMomentum = best_state["probeMomentum"]

        if "objectBuffer" in best_state:
            self.reconstruction.objectBuffer = best_state["objectBuffer"]

        if "probeBuffer" in best_state:
            self.reconstruction.probeBuffer = best_state["probeBuffer"]

        if "error" in best_state:
            self.reconstruction.error = best_state["error"]

        # --------------------------------------------------------------
        # Store results
        # --------------------------------------------------------------

        order = np.argsort(z_history)

        self.purityZValues = np.asarray(z_history)[order]
        self.purityZMetrics = np.asarray(purity_history)[order]
        self.purityZErrors = np.asarray(error_history)[order]

        self.purityBestZ = best_z
        self.purityBestValue = best_purity

        self.showReconstruction(
            self.numIterations - 1,
            force=True,
        )

        # --------------------------------------------------------------
        # Summary
        # --------------------------------------------------------------

        tqdm.tqdm.write("=" * 60)
        tqdm.tqdm.write("Adaptive purity-based z scan finished")
        tqdm.tqdm.write(f"Best z      = {best_z * 1e3:.6f} mm")
        tqdm.tqdm.write(f"Best Δz     = {(best_z - z0) * 1e6:+.2f} µm")
        tqdm.tqdm.write(f"Best purity = {best_purity:.6f}")
        tqdm.tqdm.write(f"Evaluations = {len(evaluated)}")
        tqdm.tqdm.write("=" * 60)

        return best_z, best_purity

    def purityWavelengthScan(self):
        """
        Perform a fixed-grid purity-based wavelength calibration.

        Candidate wavelengths are evaluated over a uniformly spaced range defined
        by `purityWavelengthScanRange` and
        `purityWavelengthScanPoints`. The wavelength yielding the highest
        reconstructed probe purity is retained.

        Returns:
            tuple:
                `(best_wavelength, best_purity)`.

        See Also:
                    `purityZScan`
                        Fixed-grid purity-based axial calibration.
        """

        if self.reconstruction.npsm < 2:
            raise ValueError(
                "Purity-based wavelength scanning requires at least two probe modes "
                "(reconstruction.npsm >= 2)."
            )

        wavelength0 = float(self.reconstruction.wavelength)

        self.purityWavelengthInitialGuess = wavelength0

        wavelength_values = np.linspace(
            wavelength0 - self.purityWavelengthScanRange,
            wavelength0 + self.purityWavelengthScanRange,
            self.purityWavelengthScanPoints,
        )

        purity_values = []
        error_values = []

        best_purity = -np.inf
        best_wavelength = wavelength0
        best_state = None

        tqdm.tqdm.write("")
        tqdm.tqdm.write("Starting purity-based wavelength scan")

        tqdm.tqdm.write(
            f"Initial wavelength = "
            f"{wavelength0 * 1e9:.6f} nm | "
            f"range = ±"
            f"{self.purityWavelengthScanRange * 1e9:.4f} nm | "
            f"points = {len(wavelength_values)} | "
            f"iterations/wavelength = {self.numIterations}"
        )

        tqdm.tqdm.write("")

        for wavelength_index, wavelength in enumerate(wavelength_values):
            delta_wavelength_nm = (wavelength - wavelength0) * 1e9

            tqdm.tqdm.write(
                f"[{wavelength_index + 1}/"
                f"{len(wavelength_values)}] "
                f"Reconstructing wavelength = "
                f"{wavelength * 1e9:.6f} nm "
                f"(Δλ = {delta_wavelength_nm:+.4f} nm)"
            )

            (
                purity,
                candidate_reconstruction,
            ) = self._evaluatePurityAtWavelength(wavelength)

            candidate_error = float(
                np.asarray(asNumpyArray(candidate_reconstruction.error)).reshape(-1)[-1]
            )

            purity_values.append(purity)

            error_values.append(candidate_error)

            tqdm.tqdm.write(
                f"    Probe purity = {purity:.6f} | "
                f"reconstruction error = {candidate_error:.6e}"
            )

            # Update monitor with current candidate
            self._showCandidate(candidate_reconstruction, purity)

            if purity > best_purity:
                best_purity = purity
                best_wavelength = wavelength

                best_state = {
                    "object": asNumpyArray(candidate_reconstruction.object).copy(),
                    "probe": asNumpyArray(candidate_reconstruction.probe).copy(),
                    "purityProbe": purity,
                    # object grid of this candidate; see restore below
                    "No": candidate_reconstruction.No,
                    "shape_O": candidate_reconstruction.shape_O,
                    "initialGuessObject": asNumpyArray(
                        candidate_reconstruction.initialGuessObject
                    ).copy(),
                    "dxp": float(candidate_reconstruction.dxp),
                }

                if hasattr(
                    candidate_reconstruction,
                    "spectralDensity",
                ):
                    best_state["spectralDensity"] = np.asarray(
                        candidate_reconstruction.spectralDensity
                    ).copy()

                if hasattr(
                    candidate_reconstruction,
                    "encoder_corrected",
                ):
                    best_state["encoder_corrected"] = asNumpyArray(
                        candidate_reconstruction.encoder_corrected
                    ).copy()

                if hasattr(
                    candidate_reconstruction,
                    "objectMomentum",
                ):
                    best_state["objectMomentum"] = asNumpyArray(
                        candidate_reconstruction.objectMomentum
                    ).copy()

                if hasattr(
                    candidate_reconstruction,
                    "probeMomentum",
                ):
                    best_state["probeMomentum"] = asNumpyArray(
                        candidate_reconstruction.probeMomentum
                    ).copy()

                if hasattr(
                    candidate_reconstruction,
                    "objectBuffer",
                ):
                    best_state["objectBuffer"] = asNumpyArray(
                        candidate_reconstruction.objectBuffer
                    ).copy()

                if hasattr(
                    candidate_reconstruction,
                    "probeBuffer",
                ):
                    best_state["probeBuffer"] = asNumpyArray(
                        candidate_reconstruction.probeBuffer
                    ).copy()

                if hasattr(
                    candidate_reconstruction,
                    "error",
                ):
                    best_state["error"] = np.asarray(
                        asNumpyArray(candidate_reconstruction.error)
                    ).copy()

                tqdm.tqdm.write(
                    f"    NEW BEST: wavelength = "
                    f"{best_wavelength * 1e9:.6f} nm | "
                    f"purity = {best_purity:.6f}"
                )

            tqdm.tqdm.write("")

        if best_state is None:
            raise RuntimeError(
                "Purity wavelength scan did not produce a valid purity value."
            )

        # Restore best candidate
        self.reconstruction.wavelength = best_wavelength

        self.reconstruction.dxp = best_state["dxp"]

        if "spectralDensity" in best_state:
            self.reconstruction.spectralDensity = best_state["spectralDensity"]

        # each candidate is a new Reconstruction whose object grid was sized for
        # its own z / wavelength; restore that grid with the object, or positions
        # are centred for a different No and later engines size their momentum
        # arrays from the old initialGuessObject
        self.reconstruction.No = best_state["No"]
        self.reconstruction.shape_O = best_state["shape_O"]
        self.reconstruction.initialGuessObject = best_state["initialGuessObject"]
        self.reconstruction.object = best_state["object"]

        self.reconstruction.probe = best_state["probe"]

        self.reconstruction.purityProbe = best_state["purityProbe"]

        if "encoder_corrected" in best_state:
            self.reconstruction.encoder_corrected = best_state["encoder_corrected"]

        if "objectMomentum" in best_state:
            self.reconstruction.objectMomentum = best_state["objectMomentum"]

        if "probeMomentum" in best_state:
            self.reconstruction.probeMomentum = best_state["probeMomentum"]

        if "objectBuffer" in best_state:
            self.reconstruction.objectBuffer = best_state["objectBuffer"]

        if "probeBuffer" in best_state:
            self.reconstruction.probeBuffer = best_state["probeBuffer"]

        if "error" in best_state:
            self.reconstruction.error = best_state["error"]

        # Store scan results
        self.purityWavelengthValues = np.asarray(wavelength_values)

        self.purityWavelengthMetrics = np.asarray(purity_values)

        self.purityWavelengthErrors = np.asarray(error_values)

        self.purityBestWavelength = best_wavelength

        self.purityBestWavelengthValue = best_purity

        self.showReconstruction(
            self.numIterations - 1,
            force=True,
        )

        tqdm.tqdm.write("=" * 60)
        tqdm.tqdm.write("Purity-based wavelength scan finished")

        tqdm.tqdm.write(f"Best wavelength = {best_wavelength * 1e9:.6f} nm")

        tqdm.tqdm.write(
            f"Best Δλ         = {(best_wavelength - wavelength0) * 1e9:+.4f} nm"
        )

        tqdm.tqdm.write(f"Best purity     = {best_purity:.6f}")

        tqdm.tqdm.write("=" * 60)

        return (
            best_wavelength,
            best_purity,
        )

    def adaptivePurityWavelengthScan(self):
        """
        Perform an adaptive purity-based wavelength calibration.

        The search starts from the current wavelength, expands the step in the
        direction of increasing probe purity, and then refines around the best
        candidate using progressively smaller steps.

        Returns:
            tuple:
                `(best_wavelength, best_purity)`.

        See Also:
                    `adaptivePurityZScan`
                        adaptive stepsize purity-based axial distance calibration.
        """

        if self.reconstruction.npsm < 2:
            raise ValueError(
                "Purity-based wavelength scanning requires at least two probe modes "
                "(reconstruction.npsm >= 2)."
            )

        wavelength0 = float(self.reconstruction.wavelength)

        self.purityWavelengthInitialGuess = wavelength0

        step = self.purityWavelengthInitialStep
        growth = self.purityWavelengthStepGrowth
        shrink = self.purityWavelengthStepShrink
        min_step = self.purityWavelengthMinStep
        purity_tol = self.purityWavelengthPurityTolerance
        max_evaluations = self.purityMaxEvaluations

        evaluated = {}

        best_wavelength = None
        best_purity = -np.inf
        best_state = None

        wavelength_history = []
        purity_history = []
        error_history = []

        def evaluate(wavelength):

            nonlocal best_wavelength
            nonlocal best_purity
            nonlocal best_state

            if wavelength <= 0:
                return -np.inf

            key = float(wavelength)

            if key in evaluated:
                return evaluated[key]

            (
                purity,
                candidate_reconstruction,
            ) = self._evaluatePurityAtWavelength(wavelength)

            candidate_error = float(
                np.asarray(asNumpyArray(candidate_reconstruction.error)).reshape(-1)[-1]
            )

            evaluated[key] = purity

            wavelength_history.append(wavelength)

            purity_history.append(purity)

            error_history.append(candidate_error)

            tqdm.tqdm.write(
                f"wavelength = {wavelength * 1e9:.6f} nm | "
                f"purity = {purity:.6f} | "
                f"error = {candidate_error:.6e}"
            )

            # show every evaluated candidate live, as the fixed-grid scan does
            self._showCandidate(candidate_reconstruction, purity)

            if purity > best_purity:
                best_purity = purity
                best_wavelength = wavelength

                best_state = {
                    "object": asNumpyArray(candidate_reconstruction.object).copy(),
                    "probe": asNumpyArray(candidate_reconstruction.probe).copy(),
                    "purityProbe": purity,
                    # object grid of this candidate; see restore below
                    "No": candidate_reconstruction.No,
                    "shape_O": candidate_reconstruction.shape_O,
                    "initialGuessObject": asNumpyArray(
                        candidate_reconstruction.initialGuessObject
                    ).copy(),
                    "dxp": float(candidate_reconstruction.dxp),
                }

                if hasattr(
                    candidate_reconstruction,
                    "spectralDensity",
                ):
                    best_state["spectralDensity"] = np.asarray(
                        candidate_reconstruction.spectralDensity
                    ).copy()

                if hasattr(
                    candidate_reconstruction,
                    "encoder_corrected",
                ):
                    best_state["encoder_corrected"] = asNumpyArray(
                        candidate_reconstruction.encoder_corrected
                    ).copy()

                if hasattr(
                    candidate_reconstruction,
                    "objectMomentum",
                ):
                    best_state["objectMomentum"] = asNumpyArray(
                        candidate_reconstruction.objectMomentum
                    ).copy()

                if hasattr(
                    candidate_reconstruction,
                    "probeMomentum",
                ):
                    best_state["probeMomentum"] = asNumpyArray(
                        candidate_reconstruction.probeMomentum
                    ).copy()

                if hasattr(
                    candidate_reconstruction,
                    "objectBuffer",
                ):
                    best_state["objectBuffer"] = asNumpyArray(
                        candidate_reconstruction.objectBuffer
                    ).copy()

                if hasattr(
                    candidate_reconstruction,
                    "probeBuffer",
                ):
                    best_state["probeBuffer"] = asNumpyArray(
                        candidate_reconstruction.probeBuffer
                    ).copy()

                if hasattr(
                    candidate_reconstruction,
                    "error",
                ):
                    best_state["error"] = np.asarray(
                        asNumpyArray(candidate_reconstruction.error)
                    ).copy()

                tqdm.tqdm.write(
                    f"NEW BEST: wavelength = "
                    f"{best_wavelength * 1e9:.6f} nm | "
                    f"purity = {best_purity:.6f}"
                )

            return purity

        tqdm.tqdm.write("")
        tqdm.tqdm.write("Starting adaptive purity-based wavelength scan")

        tqdm.tqdm.write(
            f"Initial wavelength = "
            f"{wavelength0 * 1e9:.6f} nm | "
            f"initial step = {step * 1e9:.4f} nm"
        )

        tqdm.tqdm.write("")

        # ------------------------------------------------------------------
        # 1. Initial three-point evaluation
        # ------------------------------------------------------------------

        p0 = evaluate(wavelength0)

        wavelength_left = wavelength0 - step

        wavelength_right = wavelength0 + step

        p_left = evaluate(wavelength_left)

        p_right = evaluate(wavelength_right)

        # ------------------------------------------------------------------
        # 2. Determine uphill direction
        # ------------------------------------------------------------------

        if p_left > p0 and p_left >= p_right:
            direction = -1

        elif p_right > p0 and p_right > p_left:
            direction = +1

        else:
            direction = 0

        # ------------------------------------------------------------------
        # 3. Expansion phase
        # ------------------------------------------------------------------

        if direction != 0:
            current_wavelength = wavelength0 + direction * step

            current_purity = evaluate(current_wavelength)

            while len(evaluated) < max_evaluations:
                step *= growth

                next_wavelength = current_wavelength + direction * step

                if next_wavelength <= 0:
                    break

                next_purity = evaluate(next_wavelength)

                improvement = next_purity - current_purity

                if improvement > purity_tol:
                    current_wavelength = next_wavelength

                    current_purity = next_purity

                    continue

                break

        # ------------------------------------------------------------------
        # 4. Refinement phase
        # ------------------------------------------------------------------

        step *= shrink

        while step >= min_step and len(evaluated) < max_evaluations:
            left_wavelength = best_wavelength - step

            right_wavelength = best_wavelength + step

            # evaluate() raises best_purity as soon as it sees a better point, so
            # compare against the best from before this round
            best_before = best_purity

            if left_wavelength > 0:
                left_purity = evaluate(left_wavelength)
            else:
                left_purity = -np.inf

            if len(evaluated) >= max_evaluations:
                break

            right_purity = evaluate(right_wavelength)

            if (
                left_purity <= best_before + purity_tol
                and right_purity <= best_before + purity_tol
            ):
                step *= shrink
                continue

        if best_state is None:
            raise RuntimeError(
                "Adaptive purity wavelength scan did not produce a valid result."
            )

        # ------------------------------------------------------------------
        # Restore best candidate
        # ------------------------------------------------------------------

        self.reconstruction.wavelength = best_wavelength

        self.reconstruction.dxp = best_state["dxp"]

        if "spectralDensity" in best_state:
            self.reconstruction.spectralDensity = best_state["spectralDensity"]

        # each candidate is a new Reconstruction whose object grid was sized for
        # its own z / wavelength; restore that grid with the object, or positions
        # are centred for a different No and later engines size their momentum
        # arrays from the old initialGuessObject
        self.reconstruction.No = best_state["No"]
        self.reconstruction.shape_O = best_state["shape_O"]
        self.reconstruction.initialGuessObject = best_state["initialGuessObject"]
        self.reconstruction.object = best_state["object"]

        self.reconstruction.probe = best_state["probe"]

        self.reconstruction.purityProbe = best_state["purityProbe"]

        if "encoder_corrected" in best_state:
            self.reconstruction.encoder_corrected = best_state["encoder_corrected"]

        if "objectMomentum" in best_state:
            self.reconstruction.objectMomentum = best_state["objectMomentum"]

        if "probeMomentum" in best_state:
            self.reconstruction.probeMomentum = best_state["probeMomentum"]

        if "objectBuffer" in best_state:
            self.reconstruction.objectBuffer = best_state["objectBuffer"]

        if "probeBuffer" in best_state:
            self.reconstruction.probeBuffer = best_state["probeBuffer"]

        if "error" in best_state:
            self.reconstruction.error = best_state["error"]

        # ------------------------------------------------------------------
        # Store results
        # ------------------------------------------------------------------

        order = np.argsort(wavelength_history)

        self.purityWavelengthValues = np.asarray(wavelength_history)[order]

        self.purityWavelengthMetrics = np.asarray(purity_history)[order]

        self.purityWavelengthErrors = np.asarray(error_history)[order]

        self.purityBestWavelength = best_wavelength

        self.purityBestWavelengthValue = best_purity

        self.showReconstruction(
            self.numIterations - 1,
            force=True,
        )

        tqdm.tqdm.write("=" * 60)
        tqdm.tqdm.write("Adaptive purity-based wavelength scan finished")

        tqdm.tqdm.write(f"Best wavelength = {best_wavelength * 1e9:.6f} nm")

        tqdm.tqdm.write(
            f"Best Δλ         = {(best_wavelength - wavelength0) * 1e9:+.4f} nm"
        )

        tqdm.tqdm.write(f"Best purity     = {best_purity:.6f}")

        tqdm.tqdm.write(f"Evaluations     = {len(evaluated)}")

        tqdm.tqdm.write("=" * 60)

        return (
            best_wavelength,
            best_purity,
        )
