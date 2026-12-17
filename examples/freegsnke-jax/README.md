# FreeGSNKE-JAX examples

These notebooks show how to use FreeGSNKE-JAX, the differentiable JAX implementation of
the FreeGSNKE static and evolutive solvers (`freegsnke.jaxify`). They use the MAST-U-like
machine in `machine_configs/MAST-U` and the coil currents in `examples/data`.

| Example notebook | Purpose |
| ------ | ------ |
| Example 02a | Learn how to use the JAX static forward solver, and compare it with the default FreeGSNKE solver. |
| Example 02b | Learn how to solve the static inverse problem with gradients from JAX: gradient descent, L-BFGS-B and nonlinear least squares. |
| Example 02c | Learn how to solve batches of static forward problems at once with `jax.vmap`, for example scans of the plasma current or of a coil current. |
| Example 05a | Learn how to use the JAX nonlinear and linear evolutive solvers, and compare them with the default FreeGSNKE evolutive solver. |
| Example 05b | Learn how to solve an evolutive inverse problem: find the active coil voltage waveforms that steer the plasma shape and current, with L-BFGS-B and nonlinear least squares. |
| Example 09a | Learn how to calculate virtual circuits from shape sensitivities obtained with JAX. |

## Running the notebooks

Install FreeGSNKE with the JAX dependencies, from the root of the repository:

```bash
pip install -e .
pip install -r requirements-jax.txt
```

Run the notebooks from this folder: they load the machine description and the coil
currents with paths relative to it (`../../machine_configs/` and `../data/`).

All the notebooks run on a CPU. Approximate run times on a laptop CPU (Apple M5):

| Example notebook | Run time |
| ------ | ------ |
| Example 02a | 20 s |
| Example 02b | 2 min |
| Example 02c | 30 s |
| Example 05a | 2 min |
| Example 05b | 5 min |
| Example 09a | 30 s |

JAX runs on a GPU too, if a CUDA-enabled JAX is installed (see the
[JAX installation instructions](https://docs.jax.dev/en/latest/installation.html)).
To force the CPU, set `JAX_PLATFORMS=cpu` before starting Jupyter.
