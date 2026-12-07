# Original PINN: preserve initial conditions in a fast-moving wave

Open `pinns.ipynb` and run all cells. Follow the [shared local/Colab setup](../README.md) first. The default `MODE="demo"` loads verified trained weights and recomputes the evaluation and plots. Set `MODE="train"` for the complete original experiment from untrained weights. Training exports a new run to `.runs/pinns/`, leaving the bundled reference unchanged.

For a shorter explanation using an ordinary Adam direction, open the [small PINN tutorial](../pinns_simple/README.md). Both versions remain available pending comparison of their measured results and presentation needs.

## Problem and original recipe

Solve `u_t + beta*u_x = 0` on `[0,2*pi] × [0,1]`, with initial condition `sin(x)` and periodicity; the final speed is 30. The raw-input `[2,50,50,50,50,1]` tanh network has 7,851 float64 parameters. The 228 constraint residuals comprise 128 initial-condition and 100 periodic conditions. The exact interior solution is used only in the final independent evaluation.

Both methods start from the same boundary-only prefit: 5,000 persistent Adam steps, learning rate `.002`, minimizing `mean(c**2)`. The bundled `initial_weights.npy` is the original **untrained** seed-0 PyTorch Linear initialization, promoted to float64. PyTorch is not required. Its parameter SHA256 is `b4967199ddc0c484a8f017c78ca1927ccc27e7674f6516ab0e18b9a880af0243`.

NUOX transforms the gradient and constraint using `A=(R.T R + mu I)^(-1/2)`, where `R` is the normalized PDE residual Jacobian. The notebook shows the Optax chain with `make_project_grad` and `optax.scale(-1)`. The PDE Jacobian and its small Gram matrix are dense; the NUOX constraint projection uses matrix-free LSMR.

The curriculum retains the original training settings:

- Phase 1: speed `1,2,4,6,8,10,15,20` × 20 updates, then speed 25 × 18; 256 fresh Sobol points, LSMR maxiter 128, atol/btol `1e-6`.
- Phase 2: speeds 25 and 30 × 40 updates; 512 fresh points, maxiter 256, atol/btol `1e-7`.
- Gamma 1, immediate projection, LSMR ctol 0 and solver damping 0. Geometry damping resets to `.001` at each speed; three damping trials, six backtracks, and maximum displacement `.5`.
- A step must strictly decrease guard PDE MSE + 10 × (IC MSE + periodic MSE).

The penalty baseline retains its original 330 attempts: 30 each at speeds `1,2,4,6,8,10,15,20,25,30`, followed by 30 more at speed 30. It uses 1,000 fresh Sobol points, equal-weight PDE/IC/periodic losses, dense Cholesky for its Gauss–Newton direction, and the original damping/backtracking recipe.

## Repair for an exhausted line search

The previous notebook stopped at update 209 and retained stale figures in later unexecuted cells. Reproducing that failure showed a minibatch direction with a positive directional derivative of the acceptance merit: shorter steps alone could not repair it. A more accurate least-squares solve did not fix the mismatch between the minibatch and guard objectives.

When the original trials are exhausted, the solver now recomputes the **PDE gradient on the same guard points** and retries the same NUOX construction with the same sampled geometry. Geometry damping resets to `.001`; this recovery has at most three damping trials and twelve backtracks. If it is exhausted, a final safeguard projects the full guard-merit gradient with zero feasibility correction, geometry damping `.001`, and positive LSMR damping in `(1, 10, 100)`, with up to sixteen backtracks. The exact damped projection is positive definite in these coordinates, so this direction descends the merit; the strict nonlinear check still protects against solve error. It still accepts only a finite, strictly lower value of the original merit function. If recovery is exhausted, training raises an error; it never silently skips a required NUOX step or labels failure as convergence. History records the recovery kind, solver damping, and merit values before/after each curriculum update.

This recovery is used only after the original search fails. The penalty baseline is unchanged.

## Feasibility refinement

The final up-to-30 correction-only updates use the same notebook NUOX optimizer with zero task gradient. Each recomputes geometry on 512 fixed seed-2029 Sobol points, with geometry damping `.001`, LSMR maxiter 256 and atol/btol `1e-10`. Adaptive solver regularization begins at 1. Four regularization trials and eight backtracks require lower nonlinear constraint MSE while guard PDE MSE remains below four times its pre-refinement value.

Refinement stops at its update budget, a training constraint maximum below `1e-7`, or when no acceptable correction exists. `REFINEMENT_STEPS=0` in training mode disables it. The exact interior solution and independent audit points do not enter training or stopping.

## Results and provenance

The audit uses a 513-by-201 field grid and 8,192 independent Sobol locations. The notebook reports initial-condition RMS/maximum, field RMSE, PDE RMS, and training time, alongside solution/error maps and recorded histories. The main presentation is the independent initial-condition error plot; periodicity remains in training and evaluation.

`reference/manifest.json` accompanies the trained parameter vectors with source/dependency versions, training settings, completed histories, measured endpoint metrics, and a checksum. The displayed demo predictions and errors are evaluated from those weights. Recorded histories and timing are labeled as reference-run measurements. A small constraint error is not an exact-feasibility certificate; the differently trained methods form a tutorial comparison, not an isolated optimizer benchmark.

Training exports weights, histories, metrics, figures, provenance, and validation together under `.runs/pinns/`. The bundled reference is only replaced after a complete fresh-kernel training run and independent checks. GPU and Colab execution must be verified on those runtimes before claiming hardware-specific results.

## Verified CPU result

| Measurement | Penalty PINN | NUOX |
|---|---:|---:|
| Field RMSE | 0.000411303 | 0.000454446 |
| PDE RMS | 0.000337563 | 0.0015668 |
| IC RMS | 0.000195382 | 1.33638e-05 |
| Maximum IC error | 0.000794785 | 7.56144e-05 |
| Periodic RMS | 0.000215157 | 2.68671e-05 |
| Training seconds, including compilation | 144.6 | 368.0 |

The full fresh-kernel training run completed all 258 NUOX curriculum updates, 30 refinement attempts, and 330 baseline attempts. Recovery counts: 3 guard-PDE gradient updates and 0 damped guard-merit updates. Every accepted curriculum step strictly reduced its original guard merit. Per-method timings exclude the shared boundary prefit, setup, and final evaluation.

These results come from one uninterrupted CPU training execution. GPU/Colab runs have not been verified in this environment. Inspect all measurements: constraint preservation and PDE residual need not improve together.
