"""Small advection model, deterministic batches and plots for the teaching notebook."""

from time import perf_counter

import jax
import jax.numpy as jnp
import matplotlib.pyplot as plt
import numpy as np
import optax
from jax.flatten_util import ravel_pytree

WIDTHS = (2, 32, 32, 1)
BETA = 1.0
COLORS = {"NUOX": "#2475b0", "Penalty PINN": "#d17934"}


def model(seed=0):
    """Return flat untrained weights and a two-layer tanh forward function."""
    keys = jax.random.split(jax.random.PRNGKey(seed), len(WIDTHS) - 1)
    layers = [
        (jax.random.normal(key, (a, b), dtype=jnp.float64) / jnp.sqrt(a),
         jnp.zeros(b, dtype=jnp.float64))
        for key, a, b in zip(keys, WIDTHS[:-1], WIDTHS[1:])
    ]
    initial, unravel = ravel_pytree(layers)

    def predict(params, points):
        hidden = points * jnp.array([1 / jnp.pi, 2.0]) - 1.0
        for index, (weights, bias) in enumerate(unravel(params)):
            hidden = hidden @ weights + bias
            if index < len(layers) - 1:
                hidden = jnp.tanh(hidden)
        return hidden.ravel()

    return initial, predict


def boundary_points():
    x = jnp.linspace(0.0, 2 * jnp.pi, 32, endpoint=False)
    t = jnp.linspace(0.0, 1.0, 32)
    return (jnp.stack([x, jnp.zeros_like(x)], axis=1),
            jnp.stack([jnp.zeros_like(t), t], axis=1),
            jnp.stack([jnp.full_like(t, 2 * jnp.pi), t], axis=1), jnp.sin(x))


def batch(index, count=256):
    key = jax.random.fold_in(jax.random.PRNGKey(2026), index)
    return jax.random.uniform(key, (count, 2), dtype=jnp.float64) * jnp.array([2 * jnp.pi, 1.0])


def train(initial, optimizer, loss, constraint, *, steps=2000, constrained=False):
    """Run the same fixed minibatches and update count for either optimizer."""
    params, state = initial, optimizer.init(initial)
    history = []
    start = perf_counter()

    @jax.jit
    def step(params, state, index):
        points = batch(index)
        objective = lambda p: loss(p, points) + (0.0 if constrained else jnp.mean(constraint(p) ** 2))
        gradient = jax.grad(objective)(params)
        update_params = (params, (), {}) if constrained else params
        updates, state = optimizer.update(gradient, state, update_params)
        return optax.apply_updates(params, updates), state

    @jax.jit
    def block(params, state, start, count):
        return jax.lax.fori_loop(start, start + count, lambda i, carry: step(*carry, i), (params, state))

    for start_index in range(0, steps, 100):
        params, state = block(params, state, start_index, min(100, steps - start_index))
        pde = float(loss(params, batch(100_000)))
        rms = float(jnp.sqrt(jnp.mean(constraint(params) ** 2)))
        if not np.isfinite(pde + rms) or not np.isfinite(np.asarray(params)).all():
            raise FloatingPointError("The teaching PINN produced nonfinite parameters or residuals.")
        history.append(dict(step=min(start_index + 100, steps), pde_mse=pde, constraint_rms=rms))
    seconds = perf_counter() - start
    name = "NUOX" if constrained else "Penalty PINN"
    print(f"{name}: {steps:,} updates in {seconds:.1f} s (including compilation).")
    return params, history, seconds


def audit(params, predict, residual, constraint):
    x, t = np.linspace(0, 2 * np.pi, 129), np.linspace(0, 1, 65)
    xx, tt = np.meshgrid(x, t)
    prediction = np.asarray(predict(params, jnp.asarray(np.c_[xx.ravel(), tt.ravel()]))).reshape(xx.shape)
    exact = np.sin(xx - BETA * tt)
    points = np.asarray(jax.random.uniform(jax.random.PRNGKey(654321), (4096, 2), dtype=jnp.float64))
    points = points * np.array([2 * np.pi, 1.0])
    ic_x, bc_t = points[:, 0], points[:, 1]
    ic = np.asarray(predict(params, jnp.asarray(np.c_[ic_x, np.zeros_like(ic_x)]))) - np.sin(ic_x)
    bc = np.asarray(predict(params, jnp.asarray(np.c_[np.zeros_like(bc_t), bc_t]))
                    - predict(params, jnp.asarray(np.c_[np.full_like(bc_t, 2 * np.pi), bc_t])))
    pde = np.asarray(residual(params, jnp.asarray(points)))
    measured = dict(rmse=float(np.sqrt(np.mean((prediction - exact) ** 2))),
                    pde_rms=float(np.sqrt(np.mean(pde ** 2))),
                    ic_rms=float(np.sqrt(np.mean(ic ** 2))),
                    ic_max=float(np.max(np.abs(ic))),
                    periodic_rms=float(np.sqrt(np.mean(bc ** 2))),
                    training_constraint_max=float(np.max(np.abs(np.asarray(constraint(params))))))
    if not all(np.isfinite(v) for v in measured.values()):
        raise FloatingPointError("Independent evaluation contains nonfinite measurements.")
    return measured, dict(x=x, t=t, prediction=prediction, exact=exact, ic_x=ic_x, ic_error=ic)


def show(results):
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.2), layout="constrained")
    for ax, (name, result) in zip(axes, results.items()):
        im = ax.imshow(result["arrays"]["prediction"], origin="lower", aspect="auto",
                       extent=[0, 2 * np.pi, 0, 1], vmin=-1, vmax=1, cmap="RdBu_r")
        ax.set(title=f"{name}\nField RMSE {result['metrics']['rmse']:.2e}", xlabel="x", ylabel="t")
    fig.colorbar(im, ax=axes[:2], shrink=.8, label="u(x,t)")
    for name, result in results.items():
        data = result["arrays"]
        order = np.argsort(data["ic_x"])
        axes[2].semilogy(data["ic_x"][order], np.maximum(np.abs(data["ic_error"][order]), 1e-16),
                         label=name, color=COLORS[name])
    axes[2].set(title="Independent initial-condition error", xlabel="x", ylabel="Absolute error")
    axes[2].legend()
    return fig


def show_history(histories):
    fig, axes = plt.subplots(1, 2, figsize=(9, 3), layout="constrained")
    for name, history in histories.items():
        steps = [row["step"] for row in history]
        axes[0].semilogy(steps, [row["pde_mse"] for row in history], label=name, color=COLORS[name])
        axes[1].semilogy(steps, [row["constraint_rms"] for row in history], label=name, color=COLORS[name])
    for ax, title in zip(axes, ("Recorded PDE loss", "Recorded training constraint RMS")):
        ax.set(title=title, xlabel="Update")
        ax.legend()
    return fig
