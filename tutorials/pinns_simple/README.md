# Small PINN: an introduction to constrained learning

Open `pinns_simple.ipynb` and run all cells. Follow the [shared local/Colab setup](../README.md) first. `MODE="demo"` loads the bundled trained weights and evaluates them live; `MODE="train"` trains both models from the same untrained initialization and writes a new checkpoint to `.runs/pinns_simple/`.

This example solves `u_t + u_x = 0` with `u(x,0)=sin(x)` and periodicity on `[0, 2*pi] × [0, 1]`. It uses a two-layer width-32 tanh network (1,185 parameters), 32 initial-condition and 32 periodic residuals, and 256 deterministic collocation points per update. The input coordinates are scaled to `[-1, 1]`. The architecture and every calculation use float64.

Both methods take 2,000 Adam-based updates at learning rate `1e-3`, from seed-0 weights, using the same minibatches. The penalty PINN minimizes PDE MSE plus the mean square of the concatenated constraint residual. NUOX projects Adam's direction before applying the learning-rate scale. Its correction fraction is `rho=0.1`; a 64-iteration LSMR budget with damping `0.1` stabilizes nonlinear corrections. Damping makes the projection approximate. This example has no curriculum, prefit, whitening, custom line search, or analytic interior training labels.

The independent audit uses a 129-by-65 field grid and 4,096 new points. It reports field RMSE, PDE RMS, initial-condition RMS/maximum, and periodic RMS. Read both task accuracy and constraint preservation; neither alone describes the complete solution. The checkpoint manifest stores the measured training time and all endpoint metrics. Training histories shown in demo mode are explicitly labeled as recorded; predictions and errors are recomputed.

The [original PINN example](../pinns/README.md) solves the harder speed-30 problem. Both versions remain available to compare teaching complexity, runtime, and measured results. They are different problems and training recipes, not an isolated optimizer benchmark.

Files:

- `pinns_simple.ipynb`: visible loss, vector constraint, NUOX optimizer, demo/training choice and evaluation.
- `simple.py`: model initialization, batches, training loop and plotting helpers.
- `reference/`: weights and a checksum-verified manifest produced by a complete training run.

Demo mode must use the settings recorded in its checkpoint. Change settings in training mode to generate a new run; reference artifacts are never overwritten automatically.

## Verified CPU result

| Measurement | Penalty PINN | NUOX |
|---|---:|---:|
| Field RMSE | 0.0155173 | 0.00645197 |
| PDE RMS | 0.0117596 | 0.0436261 |
| IC RMS | 0.0133322 | 0.00037286 |
| Maximum IC error | 0.0222533 | 0.000847649 |
| Periodic RMS | 0.00731401 | 0.000273175 |
| Training seconds, including compilation | 1.7 | 10.5 |

These measurements come from one complete clean-environment CPU training run, followed by a fresh-kernel demo run. NUOX improves field and initial-condition accuracy here, while the penalty baseline has lower PDE residual. GPU/Colab runs have not been verified in this environment.
