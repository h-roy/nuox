<p align="center">
  <img src="docs/assets/nuox-logo.png" alt="NUOX logo" width="400">
</p>

# NUOX: Constrained optimisation for JAX and Optax

**Define a loss. Define a constraint. Train with NUOX.**

NUOX provides Optax-compatible transformations for training models with differentiable equality constraints:

$$
\min_\theta \mathcal{L}(\theta)
\qquad \text{subject to} \qquad c(\theta)=0.
$$

Write your constraints as a JAX function returning residuals. NUOX projects the training direction onto the null space of the constraint Jacobian and adds a correction for existing violations. Its matrix-free least-squares solver uses Jacobian products without constructing the full parameter Jacobian.

- **A small interface:** add a constraint transform to an Optax training loop.
- **Flexible constraints:** express initial conditions, model preservation, or other differentiable equality constraints in JAX.
- **JAX-native:** work with parameter PyTrees, automatic differentiation, and JIT compilation.

## Installation

Install from a local checkout:

```bash
git clone https://github.com/h-roy/nuox.git
cd nuox
python -m pip install -e .
```

For GPU execution, install the appropriate JAX build using the [JAX installation guide](https://docs.jax.dev/en/latest/installation.html).

## Quick-start

Fit three parameters to `[1, 2, 3]`, subject to their sum being one. The workflow is **define the loss and constraint → create the optimizer → train**.

```python
import jax
import jax.numpy as jnp
import optax

from nuox import make_project_grad


# 1. Define the loss and constraint residual.
def loss_fn(params):
    return jnp.mean((params - jnp.array([1., 2., 3.])) ** 2)


def constraint_fn(params):
    return jnp.atleast_1d(params.sum() - 1.)


# 2. Create a constrained SGD optimizer.
lr = 0.05
projection = make_project_grad(
    constraint_fn,
    num_batches=1,
    gamma=0.2 / lr,  # Correct 20% of the linearized violation per step.
)
optimizer = optax.chain(projection, optax.scale(-lr))


# 3. Train with the usual JAX/Optax loop.
@jax.jit
def step(params, state):
    grads = jax.grad(loss_fn)(params)
    updates, state = optimizer.update(grads, state, (params, (), {}))
    return optax.apply_updates(params, updates), state


params = jnp.zeros(3)
state = optimizer.init(params)

for _ in range(500):
    params, state = step(params, state)

print("Parameters:", params)
print("Constraint error:", float(jnp.linalg.norm(constraint_fn(params))))
```

The constrained optimum is approximately `[-0.6667, 0.3333, 1.3333]`, with a sum of one. The numerical constraint error should be close to floating-point precision.

NUOX uses LSMR and applies projection from the first update by default. Solver tuning and warmup are optional; see the [user guide](https://h-roy.github.io/nuox/guide/).

The third argument to `optimizer.update` is `(params, constraint_args, constraint_kwargs)`. Here the constraint only needs the parameters, so its extra arguments are empty. For `constraint_fn(params, inputs)`, pass `(params, (inputs,), {})`.

### How the update works

NUOX removes the part of the proposed direction that changes the linearized constraints, then adds a correction that reduces their residual. With the final scaling `optax.scale(-lr)`, `lr * gamma` sets the fraction of the linearized violation corrected per step.

Optimizer order matters: coordinate-wise scaling after projection can change the projected direction. This quick-start uses SGD; the tutorials show the compositions used for their respective tasks.

Constraint enforcement is numerical. For nonlinear constraints, residuals depend on the step size, local linearization, feasibility, and solver accuracy. Monitor constraint error alongside the loss; constraints imposed at selected points do not guarantee satisfaction everywhere.

## Tutorials

Start with the [beginner notebook](tutorials/beginner.ipynb), then explore the
advanced examples in demo mode. Read the executed notebooks on the
[tutorials site](https://h-roy.github.io/nuox/tutorials/), or run them in Colab:

| Tutorial | What to try | Run |
| --- | --- | --- |
| [Beginner](tutorials/beginner.ipynb) | Train a tiny constrained fit on CPU. | [Colab](https://colab.research.google.com/github/h-roy/nuox/blob/tutorials-v1/tutorials/beginner.ipynb) |
| [Flow matching](tutorials/flow_matching/smile.ipynb) | Generate samples with saved teacher/student weights. | [Colab](https://colab.research.google.com/github/h-roy/nuox/blob/tutorials-v1/tutorials/flow_matching/smile.ipynb) |
| [Simple PINN](tutorials/pinns_simple/pinns_simple.ipynb) | Inspect a small constrained PDE model. | [Colab](https://colab.research.google.com/github/h-roy/nuox/blob/tutorials-v1/tutorials/pinns_simple/pinns_simple.ipynb) |
| [Original PINN](tutorials/pinns/pinns.ipynb) | Explore the more advanced PDE experiment. | [Colab](https://colab.research.google.com/github/h-roy/nuox/blob/tutorials-v1/tutorials/pinns/pinns.ipynb) |
| [LLM editing](tutorials/llm_editing/llm_editing.ipynb) | Load the saved edit and ask new questions live. | [Colab](https://colab.research.google.com/github/h-roy/nuox/blob/tutorials-v1/tutorials/llm_editing/llm_editing.ipynb) |

Each notebook keeps the loss, constraint, and NUOX optimizer visible. Advanced
notebooks default to `MODE="demo"`; set `MODE="train"` to train from scratch.
The LLM demo still loads the real model (about 1 GB on first download), so its
new answers are generated live.

Follow the [local Jupyter/VS Code setup](tutorials/README.md) to create a clean
kernel. Colab setup retrieves the complete versioned tutorial automatically.

## Documentation and development

- [Documentation](https://h-roy.github.io/nuox/)
- [Source code](https://github.com/h-roy/nuox)
- [Report a bug or suggest an example](https://github.com/h-roy/nuox/issues)

Install development dependencies and run the tests from the repository root:

```bash
python -m pip install -e ".[dev]"
python -m pytest -q
```

To preview the documentation locally:

```bash
python -m pip install -e ".[docs]"
mkdocs serve
```

Contributions, bug reports, and new tutorials are welcome.

## License

NUOX is released under the [MIT License](LICENSE).
