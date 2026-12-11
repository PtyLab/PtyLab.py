# %% [markdown]
# # CPM Multi-Wavelength
#
# This example reconstructs a mouse brain sample measured with a broadband beam. The beam contains 7 wavelengths, from 709 to 851 nm. PtyLab reconstructs one object and one probe per wavelength.
#
# **What you'll learn:**
#
# - How the wavelengths are stored in the data (`spectralDensity`)
# - How to set up a polychromatic reconstruction (`nlambda > 1`)
# - How to run it with `mPIE`
#
# !!! quote "References"
#     - Multi-wavelength ptychography (ptychographic information multiplexing): D. J. Batey, D. Claus and J. M. Rodenburg, "Information multiplexing in ptychography," Ultramicroscopy 138, 13–21 (2014). [doi:10.1016/j.ultramic.2013.12.003](https://doi.org/10.1016/j.ultramic.2013.12.003)
#
# !!! note "Before you start"
#     - **Read first:** [CPM Simulation](example_CPM_sim.md).
#     - **Data:** `Brain_smoothBeam_poly_bin8.hdf5` (about 500 MB), downloaded into `example_data/` on the first run.

# %%
import matplotlib
import matplotlib.pyplot as plt
import numpy as np
from pathlib import Path
import h5py

# %%
# import PtyLab
import PtyLab
from PtyLab import ExperimentalData
from PtyLab import Reconstruction
from PtyLab import Monitor
from PtyLab import Params
from PtyLab import Engines

# %%
from PtyLab.utils.visualisation import hsvplot, hsvmodeplot, absplot, absmodeplot

# %%
from PtyLab.io import getExampleDataFolder
import urllib.request

fileName = "Brain_smoothBeam_poly_bin8.hdf5"
filePath = getExampleDataFolder() / fileName

if not filePath.exists():
    print(f"Downloading {fileName}...")
    urllib.request.urlretrieve(
        "https://ndownloader.figshare.com/files/33950357",
        filePath,
    )
    print("Download complete.")
else:
    print(f"{fileName} found, skipping download.")

# %% [markdown]
# ## Load and prepare the data
# The file stores the wavelengths in `spectralDensity`, one value per wavelength in meters. A constant background of 10 counts is subtracted from every image; `posit` sets negative values to zero.

# %%
from PtyLab.utils.utils import posit
experimentalData = ExperimentalData(filePath, operationMode="CPM")
backgroundOffset = 10
experimentalData.entrancePupilDiameter = 0.2e-3

experimentalData.ptychogram = posit(experimentalData.ptychogram - backgroundOffset)
# show measured ptychogram in log scale. Need to close the window to continue
# experimentalData.showPtychogram() opens an interactive viewer of all frames; here we show the first one
plt.imshow(np.log10(experimentalData.ptychogram[0] + 1), cmap="gray")
plt.title("First diffraction pattern, log10(I + 1)")
plt.colorbar()
plt.show()

# %% [markdown]
# ## Monitor and parameters
# `couplingSwitch` couples the probes of neighbouring wavelengths, which have similar shapes. After each iteration every probe is mixed with its neighbours:
#
# $$P_\lambda \leftarrow (1-\alpha)\,P_\lambda + \alpha\,\frac{P_{\lambda-1}+P_{\lambda+1}}{2},$$
#
# where $P_\lambda$ is the probe at wavelength index $\lambda$ and $\alpha$ is `couplingAleph` (0 = no coupling, 1 = replace by the neighbour mean). The first and last probe use their single neighbour.

# %%
# Set monitor properties
monitor = Monitor()
monitor.figureUpdateFrequency = 5
monitor.verboseLevel = "low"  # high: plot two figures, low: plot only one figure
monitor.probeZoom = 1  # control probe plot FoV
monitor.objectZoom = 1  # control object plot FoV
monitor.probePlotContrast = 1

# %%
params = Params()
# params.gpuSwitch is detected automatically: True if CuPy finds a GPU
params.positionOrder = "random"  # 'sequential' or 'random'
params.propagatorType = "twoStepPolychrome"  # far field scaled per wavelength
params.probePowerCorrectionSwitch = False
params.modulusEnforcedProbeSwitch = True
params.comStabilizationSwitch = True
params.orthogonalizationSwitch = True
params.orthogonalizationFrequency = 5
params.intensityConstraint = "standard"  # standard fluctuation exponential poission
params.couplingSwitch = True
params.couplingAleph = 0.5

# %% [markdown]
# ## Reconstruction
# `nlambda` is set to the number of wavelengths, so the object and probe arrays get one entry per wavelength. The wavelengths are mutually incoherent, so the model adds their diffraction intensities:
#
# $$I_j(\mathbf{q}) = \sum_{\lambda=1}^{n_\lambda} \left|\mathcal{P}_\lambda\left\{P_\lambda(\mathbf{r})\,O_\lambda(\mathbf{r}-\mathbf{r}_j)\right\}\right|^2,$$
#
# where $I_j$ is the modeled pattern at scan position $\mathbf{r}_j$, $\mathbf{q}$ the detector coordinate, $P_\lambda$ and $O_\lambda$ the probe and object at wavelength $\lambda$, $\mathcal{P}_\lambda$ the propagator to the detector and $n_\lambda$ = `nlambda`.
#
# The far-field pattern grows with the wavelength, by 20 % from 709 to 851 nm, but all wavelengths share one detector grid. A plain Fraunhofer propagator ignores this. `twoStepPolychrome` handles it in two steps, with the reference wavelength $\lambda_0$ (the first entry of `spectralDensity`):
#
# - **Step 1, per wavelength:** propagate the exit wave $\psi_\lambda = P_\lambda O_\lambda$ over the short extra distance $z(1-\lambda_0/\lambda)$, which is zero for $\lambda_0$ itself: $\tilde\psi_\lambda = \mathcal{A}_{z(1-\lambda_0/\lambda)}\{\psi_\lambda\}$.
# - **Step 2, shared:** one Fraunhofer step at $\lambda_0$, the same for all wavelengths: $\mathcal{P}_\lambda\{\psi_\lambda\} = \mathcal{F}\{Q_{\lambda_0}\,\tilde\psi_\lambda\}$.
#
# Here $\mathcal{A}_d$ is angular-spectrum propagation over distance $d$, $z$ = `zo` the sample-detector distance, $Q_{\lambda_0}$ the Fresnel quadratic phase for $\lambda_0$ and $z$, and $\mathcal{F}$ the Fourier transform. After both steps, every wavelength lands on the right detector coordinates.
#
# All probes start as the same flat circle.

# %%
reconstruction = Reconstruction(experimentalData, params)
reconstruction.No = 2**10
reconstruction.nlambda = len(reconstruction.spectralDensity)

# initialize probe and object and related params
reconstruction.initialProbe = "circ"
reconstruction.initialObject = "ones"
reconstruction.initializeObjectProbe()

# %% [markdown]
# ## Run mPIE
# Reconstruct for 100 iterations. The monitor shows the object and probe of each wavelength.

# %%
mPIE = Engines.mPIE(reconstruction, experimentalData, params, monitor)
mPIE.numIterations = 100
mPIE.betaProbe = 0.25
mPIE.betaObject = 0.25
mPIE.reconstruct()

# %% [markdown]
# ## Result
# Below is the object at the shortest and longest wavelength, cropped to the scanned area (brightness is the amplitude, hue the phase).

# %%
c, h = reconstruction.No // 2, 350  # object center and half-width of the scanned area, in pixels
fig, axes = plt.subplots(1, 2, figsize=(10, 4.8))
for ax, l in zip(axes, [0, -1]):
    hsvplot(reconstruction.object[l, 0, 0, 0, c - h : c + h, c - h : c + h], ax=ax, pixelSize=reconstruction.dxo, axisUnit="mm")
    ax.set_title(f"Object, {reconstruction.spectralDensity[l] * 1e9:.0f} nm")
plt.tight_layout()
plt.show()

# %%
# now save the data
# saves the result as HDF5, plus a PNG of the final reconstruction
reconstruction.saveResults('reconstruction.hdf5', snapshot=monitor)
