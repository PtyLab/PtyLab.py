# PtyLab.py

!!! note "Work in Progress 🚧"
    This documentation is currently work in progress, so some details may be missing. Please open an [issue](https://github.com/PtyLab/PtyLab.py/issues) if something does not match the code.

PtyLab is an inverse modeling toolbox for **conventional (CPM)** and **Fourier (FPM)** ptychography in a unified framework. See the [paper](https://opg.optica.org/oe/fulltext.cfm?uri=oe-31-9-13763&id=529026) for details. If you like the package, drop a star and if you use this in your research, please [cite](#citation) us too.

<div class="grid cards" markdown>

-   :material-rocket-launch-outline:{ .lg .middle } **Getting Started**

    ---

    Install PtyLab.py and run a first reconstruction.

    [:octicons-arrow-right-24: Getting Started](getting-started/installation.md)

-   :material-notebook-outline:{ .lg .middle } **Examples**

    ---

    CPM and FPM reconstructions on simulated and real data.

    [:octicons-arrow-right-24: Examples](examples/index.md)

-   :material-book-open-variant:{ .lg .middle } **User Guide**

    ---

    Data format, engines and parameters explained.

    [:octicons-arrow-right-24: User Guide](user-guide/index.md)

-   :material-code-braces:{ .lg .middle } **API Reference**

    ---

    Every class and function, from the docstrings.

    [:octicons-arrow-right-24: API Reference](api/index.md)

</div>

## Key features

- **Classic engines**: ePIE, mPIE, mqNewton, qNewton
- **Advanced corrections**: position correction, defocus correction (zPIE), angle correction (aPIE), orthogonal probe relaxation (OPR)
- **Multi-modal**: multi-slice, multi-wavelength, mixed-state object and probe
- **Multiple propagators**: Fraunhofer, Fresnel, Angular Spectrum (ASP), scaled ASP, polychromatic variants
- **GPU acceleration**: same code runs on CPU and GPU (NumPy/CuPy)
- **Live monitor**: follow the object, probe, error metric and any corrected parameters (scan positions, sample-detector distance, wavelength, angle) as the iterations run
- **Differentiable ptychography** *(work in progress)*: optional PyTorch module for gradient-based reconstruction with custom models, losses and constraints, see the [guide](differentiable/overview.md)

## How it works

PtyLab.py is built around a 6D array `(nlambda, nosm, npsm, nslice, N, N)`, i.e. wavelengths, object and probe state mixtures, depth slices, then the frame.

A reconstruction uses five classes: `ExperimentalData`, `Reconstruction`, `Params`, `Engine` and `Monitor`.

```mermaid
flowchart LR
    file[(HDF5 data)] --> exp[ExperimentalData]
    exp --> recon["Reconstruction<br/>(object, probe)"]
    exp & recon & params[Params] --> engine["Engine<br/>(ePIE, mPIE, ...)"]
    engine -.->|updates| recon
    engine <-->|each iteration| corr["Optional corrections:<br/>positions, distance, angle"]
    engine -.-> mon["Monitor<br/>live plots"]
    corr -.-> mon
    engine -->|reconstruct| out["Saved to HDF5<br/>object, probe, error,<br/>corrected parameters"]
```

`PtyLab.easyInitialize()` creates all five from one HDF5 file, see the [Quick Start](getting-started/quickstart.md).

## Demo

Try the demo in Google Colab:

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/PtyLab/PtyLab.py/blob/main/demo.ipynb)

![Reconstruction demo](https://raw.githubusercontent.com/PtyLab/PtyLab.py/main/assets/recon.gif)

## Citation

If you use this package, please cite:

```bibtex
@article{Loetgering:23,
    author = {Lars Loetgering and Mengqi Du and Dirk Boonzajer Flaes and Tomas Aidukas and Felix Wechsler and Daniel S. Penagos Molina and Max Rose and Antonios Pelekanidis and Wilhelm Eschen and J\"{u}rgen Hess and Thomas Wilhein and Rainer Heintzmann and Jan Rothhardt and Stefan Witte},
    journal = {Opt. Express},
    number = {9},
    pages = {13763--13797},
    publisher = {Optica Publishing Group},
    title = {PtyLab.m/py/jl: a cross-platform, open-source inverse modeling toolbox for conventional and Fourier ptychography},
    volume = {31},
    month = {Apr},
    year = {2023},
    doi = {10.1364/OE.485370},
}
```