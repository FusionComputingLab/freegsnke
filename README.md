
<div align="center">
  <img src="https://freegsnke-static-images-bucket.s3.eu-west-2.amazonaws.com/freegsnke_logo.png" alt="FreeGSNKE Logo" width="200"><br><br>
</div>

# FreeGSNKE: Free-boundary Grad-Shafranov Newton-Krylov Evolve

<div align="center">
  <p>
    <a href="https://github.com/FusionComputingLab/freegsnke/actions/workflows/tests.yml"><img src="https://github.com/FusionComputingLab/freegsnke/actions/workflows/tests.yml/badge.svg" alt="Tests"></a>
    <a href="https://pypi.org/project/freegsnke/"><img src="https://img.shields.io/pypi/v/freegsnke.svg" alt="PyPI version"></a>
    <a href="https://pypi.org/project/freegsnke/"><img src="https://img.shields.io/pypi/pyversions/freegsnke.svg" alt="Python versions"></a>
    <a href="https://www.gnu.org/licenses/lgpl-3.0"><img src="https://img.shields.io/badge/License-LGPLv3-blue.svg" alt="License: LGPL v3"></a>
    <a href="https://docs.freegsnke.com"><img src="https://img.shields.io/badge/docs-latest-brightgreen.svg" alt="Docs"></a>
    <a href="https://github.com/psf/black"><img src="https://img.shields.io/badge/code%20style-black-000000.svg" alt="Code style: black"></a>
  </p>
</div>

> [!IMPORTANT]
> **This is the `freegsnke-jax` branch: FreeGSNKE-JAX**
>
> This branch adds FreeGSNKE-JAX (`freegsnke.jaxify`), a [JAX](https://github.com/jax-ml/jax) implementation of the FreeGSNKE static and evolutive Newton-Krylov solvers. The solvers are differentiable end to end, so you can:
> - take exact gradients of any plasma quantity with respect to coil currents, voltages and profile parameters (implicit differentiation through the solver);
> - solve static inverse and evolutive inverse problems with gradient-based optimisers;
> - compute shape sensitivities and virtual circuits;
> - solve batches of equilibria at once with `jax.vmap`, on CPUs or GPUs.
>
> The default (NumPy) FreeGSNKE solvers are unchanged and work as described in the rest of this page. The release that goes with the FreeGSNKE-JAX paper is tagged [`freegsnke-jax-v0p1`](https://github.com/FusionComputingLab/freegsnke/tree/freegsnke-jax-v0p1).
>
> **Installing FreeGSNKE-JAX.** Set up an environment as in [Stage one](#stage-one-set-up-a-python-environment) below (Python 3.10 or later), then install from source:
> ```bash
> git clone -b freegsnke-jax https://github.com/FusionComputingLab/freegsnke.git
> cd freegsnke
> pip install -e .
> pip install -r requirements-jax.txt
> ```
> This installs JAX for CPU. To run on a GPU, install a CUDA-enabled JAX instead (see the [JAX installation instructions](https://docs.jax.dev/en/latest/installation.html)). Double precision is needed: the examples call `jax.config.update("jax_enable_x64", True)` before anything else.
>
> **Examples.** Notebooks for the static forward, static inverse, batched static, evolutive forward and evolutive inverse solvers, and for virtual circuits, are in [`examples/freegsnke-jax/`](examples/freegsnke-jax/). Its [README](examples/freegsnke-jax/README.md) lists what each notebook covers and how long it takes to run.

FreeGSNKE (pronounced "free-gee-snake") is a **Python**-based code for **simulating the evolution of free-boundary tokamak plasma equilibria**.

**NOTE:**  We recommended reading this page in its entirety before attempting to install or run FreeGSNKE!

## Table of contents

- [Capabilities](#capabilities)
- [Coordinate and flux conventions](#coordinate-and-flux-conventions)
- [Feature roadmap](#feature-roadmap)
- [Getting started](#getting-started)
- [Installation](#installation)
  - [Installing with pip](#installing-with-pip)
  - [Installing with UDA](#installing-with-uda)
  - [Installing from source](#installing-from-source)
  - [Extras (for contributing)](#extras-for-contributing)
- [Contributing](#contributing)
  - [Issues](#issues)
  - [Pull requests](#pull-requests)
- [References](#references)
- [Funding](#funding)
- [License](#license)
- [History](#history)

## Capabilities
FreeGSNKE is capable of solving both **static** (time-<u>in</u>dependent) and **evolutive** (time-dependent) **free-boundary equilibrium problems**. For **fixed-boundary** problems we recommend using FreeGS.

FreeGSNKE can solve:

| Problem Type | Objective | Example use cases | 
| --- | --- | --- |
| **Static forward** | **Solve for the plasma equilibrium** using user-defined poloidal field coil currents, passive structure currents, and plasma current density profiles. | Plasma scenario design and shape control. Equilibrium library generation (for emulation). Initial condition generation for evolutive simulations. Vitual circuit design. |
| **Static inverse** | **Estimate poloidal field coil currents** using user-defined constraints (e.g. isoflux and X-point locations) and plasma current density profiles for a desired plasma equilibrium shape. | Plasma scenario design. Optimisation of poloidal field coil or magnetic probe locations. |
| **Evolutive forward** | **Solve simultaneously for the plasma equilibrium, the poloidal field coil (and passive structure) currents, and the total plasma current over time from an initial equilibrium** using user-defined time-dependent poloidal field coil voltages and plasma current density profile parameters. | Full shot simulations (with or without control). Vertical stability analysis. |

These problems can be solved in a **user-specified tokamak geometry** that can include:

| Tokamak feature | Purpose | Properties | Element in image below | 
| ------ | ------ | ------ | ------ |
| Active poloidal field coils | Can be assigned (voltage-driven) currents that influence plasma shape and position. | Locations, sizes (areas), wirings (series/anti-series), polarities (+1 or -1), resistivities (of coil materials), and number of windings. | Blue rectangles |
| Passive conducting structures  | Can be assigned induced eddy currents that also impact plasma shape and position. In evolutive forward mode, these are solved self-consistently. | Locations, sizes, orientations (if available), and filaments (as passives can be refined if needed). | Dark grey parallelograms |
| Wall and/or limiter contours  | Confines the plasma boundary (for computational purposes). | Locations; the limiter contour must lie strictly inside the equilibrium solution domain. | Solid black line |
| Magnetic diagnostic probes  | Can measure the poloidal flux (fluxloops) or the magnetic field strength (pickup coils) at specified locations. | Locations (for both) and orientations (for pickup coils). | Orange diamonds (fluxloops) and brown dots/lines (pickup coils) |

Static Grad-Shafranov problems are solved using **fourth-order accurate finite differences** and a **purpose-built Newton-Krylov method** for additional **stability and convergence** speed (over the Picard iterations used in FreeGS). An implicit Euler method and the same Newton-Krylov solver are used to tackle the evolutive problem.

<div align="center">
<video autoplay width="650" src="https://github.com/user-attachments/assets/0f0207f9-1c5e-451e-b45e-24e7c9589154" />
</div>

In the left panel above we show an example of a dynamic equilibrium calculated using FreeGSNKE's forward solver, simulating the flat-phase of a **MAST-U** plasma discharge. On the right is the sequence of EFIT equilibrium reconstructions from the actual MAST-U shot (re-plotted using FreeGSNKE). We can see clear agreement between the simulation and the reconstructions in both the plasma shape and the currents in the poloidal field coils, illustrating FreeGSNKE's accuracy. The contours represent constant poloidal flux and the different tokamak features are plotted in various colours (refer back to table above - noting magnetic probes not shown here).

## Coordinate and flux conventions

FreeGSNKE uses the magnetic sign and flux conventions inherited from FreeGS. Internally, the poloidal flux function `psi` is stored in Webers per radian (`Wb/rad`, equivalently `Webers/2pi`) and `B_p = grad(psi) x grad(phi)` in the usual right-handed cylindrical coordinate system `(R, phi, Z)`. The toroidal field function is `F = R B_phi`, and the plasma current `Ip` is the integral of `J_phi` over the poloidal cross-section.

Using the Sauter-Medvedev COCOS sign flags, these internal equations correspond to a **COCOS-7-like convention**: `exp_Bp = 0`, `sigma_Bp = -1`, `sigma_RpZ = +1`, and `sigma_rhotp = +1`.

The low-level `cocos` argument in the current FreeGSNKE G-EQDSK parser is only a partial conversion helper: `cocos < 10` leaves `psi` in `Wb/rad`, while `cocos > 10` divides `psi`, `simagx`, and `sibdry` by `2pi`. It does not apply the full set of sign changes required to transform arbitrary COCOS conventions. In practical terms, when importing or exporting equilibria from external tools, check both the `2pi` flux scaling and the signs of `psi`, `Ip`, `B_phi`, `F`, and `q`. The higher-level FreeGSNKE equilibrium import path should also be validated for your use case before relying on it in production workflows.

## Feature roadmap
FreeGSNKE is constantly evolving and so we hope to provide users with more advanced features over time:

**Short term**:
- [JAX](https://github.com/jax-ml/jax)-ification of the core Newton-Krylov solvers for auto-differentiability: done on this branch (FreeGSNKE-JAX, see the [notice at the top of this page](#freegsnke-free-boundary-grad-shafranov-newton-krylov-evolve)).
- Integration with the IMAS data formats. 

**Long term**:
- Implementation of the current diffusion equation. 
- Coupling with transport solvers. 
- Coupling with [MOOSE](https://mooseframework.inl.gov/) to quantify electromagnetic loads on tokamak structures during vertical displacement events. 


## Getting started

**Get familiar with FreeGSNKE**: start with the FreeGSNKE user guide and examples below. The original [FreeGS documentation](https://freegs.readthedocs.io/en/latest/) provides useful background, but does not define the FreeGSNKE APIs, algorithms or complete physics.

**After installation (see below), check out the FreeGSNKE user guide**: the FreeGSNKE docs are hosted at [docs.freegsnke.com](https://docs.freegsnke.com/), and the [user guide](https://docs.freegsnke.com/user_guide/) contains several examples to get started. You can also build the documentation yourself by following the instructions in the `docs/README.md` file. The user guide is built from Jupyter notebooks in the `examples/` directory, where you can also find more demos beyond those included in the user guide.

**Refer to the documentation**: once you are a bit more familiar with FreeGSNKE, have a look through the [API documentation](https://docs.freegsnke.com/api/freegsnke).

**References**: check out the references at the bottom of this page for even more detailed information about FreeGSNKE and how it is being used in the community!

**Questions**: for questions or queries about the code, first check the examples, then the documentation, then the references, and then the open/closed issues tab. If those sources don't answer your query, please open an issue and use the 'question' label.


## Installation

FreeGSNKE can be installed using pip or built from source.

FreeGSNKE supports Python 3.10 through 3.14. Python and scientific dependency
compatibility are tested with the numerical solvers and evolution machinery
together in this repository.

### Installing with pip

The following stages describe how to set up a virtual environment and install FreeGSNKE with pip.

#### Stage one: set up a Python environment

The recommended way to install FreeGSNKE is inside a virtual environment, for example using conda or venv. The instructions in this stage will set up a conda environment:

1. Install the latest [Miniforge](https://github.com/conda-forge/miniforge) distribution for your operating system.

2. Create a new conda environment with:

   ```shell
   conda create -n freegsnke python=3.10 pip
   ```
3. Activate the new environment with:

   ```shell
   conda activate freegsnke
   ```

#### Stage two: install FreeGSNKE

   ```shell
   pip install freegsnke
   ```

The Grad-Shafranov solver and its supporting numerical modules are included in this installation.

If you are planning to develop FreeGSNKE, see the [installing from source](#installing-from-source) section below instead.

### Installing with UDA

FreeGSNKE also interfaces with [UDA](https://github.com/ukaea/UDA), for example, to simulate past MAST-U shots. See examples 6a, 6b and 6c for more information. If you require this functionality and have the necessary privileges, follow these steps to install the required packages:

1. Log into your account at https://gitlab.ukaea.uk/ and follow the instructions [here](https://docs.gitlab.com/user/ssh/) to set up an SSH key to communicate with the CCFE GitLab instance.
2. Establish a connection to the UKAEA VPN.
3. Set up your environment as in Stage 1 above, then specify the `uda` extra in place of Stage 2:
   ```shell
   pip install freegsnke[uda]
   ```
4. Finally, install the uda-mast package in your environment: 
   ```shell
   pip install "uda-mast @ git+ssh://git@gitlab.ukaea.uk/MAST-U/mastcodes.git@1.3.10#subdirectory=uda/python"
   ```

### Installing from source

To install FreeGSNKE from source, set up your environment as in Stage 1 above. 

Then, clone the repository:

```
git clone https://github.com/FusionComputingLab/freegsnke
```

Inside your environment, run the following from the FreeGSNKE root directory:

```shell
pip install -e ".[dev]"
```

This will install FreeGSNKE in editable mode, including the optional development dependencies.

Backend development takes place directly in the native `freegsnke` modules.

If you are planning to make code contributions, see the [pull requests](#pull-requests) section below.

### Extras (for contributing)

If contributing code (see below), please also install the [pre-commit](https://pre-commit.com/) hooks by running the following in the root FreeGSNKE directory after (from source) installation:
```shell
pre-commit install
```

The hooks include formatting the code with [black](https://github.com/psf/black) and sorting imports with [isort](https://github.com/pycqa/isort).

Before opening a PR, also strip the outputs from any notebooks in `examples/` that you've added or modified — CI rejects PRs where they're still present (see below), but they are **not** cleared automatically on every commit, so you're free to keep outputs in your local, unpushed notebooks while developing. To strip them, run (for example):
```shell
nbstripout examples/"your_notebook.ipynb"
```
[nbstripout](https://github.com/kynan/nbstripout) is installed as part of the `dev` extra above.

## Contributing

We welcome contributions including **issues**, **questions**, **bug fixes**, and **new features** for FreeGSNKE. See [CONTRIBUTING.md](CONTRIBUTING.md) for the full contributor guide, [CODE_OF_CONDUCT.md](CODE_OF_CONDUCT.md) for community standards, and [SECURITY.md](SECURITY.md) for reporting security issues. To get started, consider opening an issue on the project's homepage.

### Issues
**When opening an issue, please do the following**:
- Double check that you have been using the latest version of the code as your issue/question/bug/feature might have been addressed in later releases.
- Search the open/closed issues to see if your issue has already been suggested/addressed.
- If the issue still persists, open a new issue and include the following information:
    - a brief overview\justification of the issue/question/bug/feature.
    - an explanation of the expected behaviour and the observed behaviour.
    - if possible, a minimum working example for reproducibility.
    - if possible, provide details of the culprit and a suggested fix.
    - if possible, provide screenshots/diagrams (these are very helpful!).

### Pull requests
**When opening a pull request (PR), please do the following**:
- Open the PR with a clear title and description of what changed and why.
- If the PR addresses an open issue, reference it in the description (e.g. `Closes #123`).
- Make sure the [pre-commit](https://pre-commit.com/) hooks pass in the CI. These will run automatically when you commit if you have installed the pre-commit hooks (see above). 
- Make sure the full test [pytest](https://docs.pytest.org/en) suite passes locally (`python -m pytest -v`); CI re-runs it against Python 3.10, 3.12, and 3.14. Specific tests can be run with, e.g. `python -m pytest -v freegsnke/tests/test_static_solver.py`. 
- Keep docstring coverage above the 95% threshold enforced in CI by [interrogate](https://interrogate.readthedocs.io/).
- Clear the outputs of any Jupyter notebooks you've added or modified in `examples/` (e.g. with `nbstripout`, see above) — CI checks the notebooks on the PR branch and rejects it if any still have outputs, but nothing strips them for you locally.
- Update the user documentation, API documentation, and notebook examples if the PR changes FreeGSNKE's behaviour or public API.
- Note that the notebook execution checks only run once a maintainer applies the `ready-for-final-tests` label, so don't expect them to appear immediately when you open the PR.

If your bug fix or feature addition includes a change to how FreeGSNKE fundamentally works or requires a change to the API, be sure to document this appropriately in the user documentation, API documentation, and by writing/changing in the notebook examples (or perhaps a new one) where appropriate. Also be sure to fully justify why such changes are needed.

Thank you for contributing!

## References

If you make use of FreeGSNKE, please cite our work:

```bibtex
@article{amorisco2024,
	title = {{FreeGSNKE}: A Python-based dynamic free-boundary toroidal plasma equilibrium solver},
  author = {Amorisco, N. C. and Agnello, A. and Holt, G. and Mars, M. and Buchanan, J. and Pamela, S.},
	journal = {Physics of Plasmas},
	volume = {31},
	number = {4},
	pages = {042517},
	year = {2024},
  doi = {10.1063/5.0188467},
}
```

Here are a list of FreeGSNKE papers that describe or use the code: 


- N. C. Amorisco et al, "FreeGSNKE: A Python-based dynamic free-boundary toroidal plasma equilibrium solver", Physics of Plasmas, **31**, 042517 (2024). DOI: [10.1063/5.0188467](https://doi.org/10.1063/5.0188467).
- A. Agnello et al, "Emulation techniques for scenario and classical control design of tokamak plasmas", Physics of Plasmas, **31**, 043091 (2024). DOI: [10.1063/5.0187822](https://doi.org/10.1063/5.0187822).
- K. Pentland et al, "Validation of the static forward Grad-Shafranov equilibrium solvers in FreeGSNKE and Fiesta using EFIT++ reconstructions from MAST-U", Physica Scripta, **100**, 025608 (2025). DOI: [10.1088/1402-4896/ada192](https://iopscience.iop.org/article/10.1088/1402-4896/ada192).
- K. Pentland et al, "Multiple solutions to the static forward free-boundary Grad-Shafranov problem on MAST-U", Nuclear Fusion (2025). DOI: [10.1088/1741-4326/adf3cc](https://iopscience.iop.org/article/10.1088/1741-4326/adf3cc). 
- P. Cavestany et al, "Real-time applicability of emulated virtual circuits for tokamak plasma shape control", 2025 IEEE Conference on Control Technology and Applications (2025). DOI: [10.1109/CCTA53793.2025.11151371](https://ieeexplore.ieee.org/document/11151371).
- K. Pentland et al, "The FreeGSNKE Pulse Design Tool (FPDT): a computational framework for evolutive plasma scenario and control design", Plasma Physics and Controlled Fusion (2026). DOI:[10.1088/1361-6587/ae8b29](https://iopscience.iop.org/article/10.1088/1361-6587/ae8b29).
- A. Ross et al, "Real-time virtual circuits for plasma shape control via neural network emulators", arXiv (2026). arXiv:[2605.14939](https://arxiv.org/abs/2605.14939).
- K. Pentland et al, "Real-time virtual circuits for plasma shape control via neural network surrogates: dynamic validation in closed-loop simulations", arXiv (2026). arXiv:[2604.00781](https://arxiv.org/abs/2604.00781).
- M. Marshall et al, "Real-time virtual circuits for plasma shape control via neural network surrogates: integration and testing in the MAST-U PCS", arXiv (2026). arXiv:[2608.26216](https://arxiv.org/abs/2608.26216).
- N. C. Amorisco et al, "Real-time virtual circuits for plasma shape control via neural network surrogates: experimental demonstration on MAST Upgrade", arXiv (2026). arXiv:[2608.28468](https://arxiv.org/abs/2608.28468).

If you would like your FreeGSNKE-related paper to be added, please let us know!


## Funding

This work was funded under the Fusion Computing Lab collaboration between the STFC Hartree Centre and the UK Atomic Energy Authority. 

## License

FreeGSNKE is distributed under the GNU Lesser General Public License v3.0. See the [LICENSE](LICENSE) and [COPYRIGHT](COPYRIGHT) files or the [GNU website](https://www.gnu.org/licenses/lgpl-3.0.en.html) for more details.

The authors are also willing to discuss alternative licensing arrangements if required.

## History

FreeGSNKE spun out of the original [FreeGS](https://github.com/freegs-plasma/freegs) project. Originally, [FreeGS4E](https://github.com/FusionComputingLab/freegs4e) was set up as a form of FreeGS to provide the reusable magnetostatic machinery backend for FreeGSNKE, while FreeGSNKE owned the higher-level algorithms and physics to solve forward static and evolutive free-boundary Grad-Shafranov problems. The FreeGS4E repository is now archived, and the FreeGSNKE repository has been updated to own what was previously FreeGS4E.

The FreeGSNKE team would like to acknowledge [Ben Dudson](https://github.com/bendudson) and other FreeGS authors for their contributions to the original FreeGS codebase, especially for making the tool free and open-source. We would also like to thank Ben for his support during development of the FreeGSNKE codebase.
