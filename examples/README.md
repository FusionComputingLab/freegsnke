# Examples

These example Jupyter notebooks are intended to be the **first port of call for new users** trying to get up to speed with the basics of simulating Grad-Shafranov equilibria using FreeGSNKE (the numbering represents approximately increasing complexity!). Most examples will use a MAST-U-like tokamak machine, unless otherwise specified.

| Example notebook | Purpose | Who can use it? |
| ------ | ------ | ------ |
| Example 00 | Learn how to build a generic tokamak object. | Anyone |
| Example 01a | Learn how to use the static inverse solver. | Anyone |
| Example 01b | Learn how to use more advanced features of the static inverse solver. | Anyone |
| Example 01c | Learn how to construct some advanced divertor configurations using the static inverse solver. | Anyone |
| Example 02a | Learn how to use the static forward solver. | Anyone |
| Example 02b | Learn how to use alternate plasma flux guesses in the static solvers. | Anyone |
| Example 02c | Learn how to use optional performance features in static solves. | Anyone |
| Example 03a | Learn how to extract results from a calculated equilibrium. | Anyone |
| Example 03b | Learn how to read/write equilibrium data to/from a geqdsk file, via FreeQDSK. | Anyone |
| Example 03c | Learn how to read/write equilibrium data to/from an IMAS equilibrium IDS (netCDF), via IMAS-Python. | Anyone |
| Example 03d | Learn how to read/write equilibrium data to/from a geqdsk file, via eqdsk (an alternative to FreeQDSK). | Anyone |
| Example 03e | Learn how to build the circuit + plasma equation state space matrices (for control modelling) from a calculated equilibrium.  | Anyone |
| Example 04 | Learn how to use the magnetic probes object. | Anyone |
| Example 05a | Learn how to use the nonlinear and linear (with GS) evolutive solver to simulate time-dependent equilibria. | Anyone |
| Example 05b | Learn how to use the linear evolutive solver without solving GS at each timestep. | Anyone |
| Example 05c | Learn how to use the linear evolutive solver (with or without solving GS) with automatic relinearisation enabled. | Anyone |
| Example 06a/b | Simulate (static) MAST-U equilibria over an entire shot using inputs from EFIT++ (requires internal UKAEA MAST-U database). | UKAEA employees + collaborators |
| Example 07a | Static inverse solve in the "Anamak" toy tokamak. | Anyone |
| Example 07b | Static inverse solve in a SPARC-like tokamak. | Anyone |
| Example 07c | Static inverse solve in an ITER-like tokamak. | Anyone |
| Example 07d | Static forward solve in an EAST-like tokamak. | Anyone |
| Example 07e | Static inverse solve in a KSTAR-like tokamak. | Anyone |
| Example 07f | Static inverse solve in a DIII-D-like tokamak. | Anyone |
| Example 07g | Static forward solve in the MAST tokamak, using input data from FAIR-MAST. | Anyone |
| Example 07h | Static forward solve in a STEP-like tokamak. | Anyone |
| Example 09 | Learn how to use and build virtual circuits for plasma shape control. | Anyone |
| Example 10 | Learn how to calculate growth rates associated with vertically unstable modes. | Anyone |
| Example 11 | Learn how to use the evolutive solver alongside a virtual plasma control system (FreeGSNKE Pulse Design Tool). | Anyone |
| Example 12a | Learn how to up-down "symmetrise" a tokamak (enabling faster evolutive simulations). | Anyone |
| Example 12b | Learn how to run a closed-loop Pulse Design Tool simulation in a symmetric machine (Anamak). | Anyone |
| Example 12c | Learn how to run a closed-loop Pulse Design Tool simulation in a symmetric machine (MAST-U-like). | Anyone |

Examples of the differentiable JAX solvers (FreeGSNKE-JAX) are in the [`freegsnke-jax`](freegsnke-jax/) folder, with their own [README](freegsnke-jax/README.md).

If a new example has been created, please add a new line to the table explaining its purpose!
