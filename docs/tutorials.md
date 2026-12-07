# Tutorials

Start with the **[beginner notebook](generated/beginner.md)**. It shows the full
workflow in a small CPU example: define a loss, return constraint residuals,
create the NUOX optimizer, and train. There are no model downloads.

Read the executed notebooks here, or use their **Open in Colab** links to run
them. The advanced notebooks default to **demo mode**, loading reference weights
and generating fresh predictions. Set `MODE = "train"` to reproduce training
from scratch. Recorded training curves are labeled separately from live results.

| Tutorial | What you learn | Default demonstration |
| --- | --- | --- |
| [Beginner](generated/beginner.md) | Add an equality constraint to an Optax loop. | Train three parameters on CPU and inspect loss/constraint curves. |
| [One-step flow matching](generated/flow-matching.md) | Preserve teacher velocities while learning a generator. | Generate samples with saved teacher and student weights. |
| [Simple PINN](generated/pinns-simple.md) | Express initial and periodic conditions as residuals. | Evaluate a small advection model trained using Adam and NUOX. |
| [Original PINN experiment](generated/pinns.md) | Apply NUOX inside a more advanced PDE solver. | Evaluate the curriculum-trained model and penalty baseline. |
| [LLM editing](generated/llm-editing.md) | Learn an edited fact with a weight-space preservation constraint. | Load Qwen and a saved edit, then ask new questions. |

Both PINN versions are included in a [measured comparison](generated/pinn-comparison.md). Their PDE speeds and training
recipes differ; inspect accuracy, constraint error, complexity, and measured
runtime before choosing which example fits your presentation.

## Run locally

Clone the repository and create a clean Python 3.11–3.13 environment:

```bash
git clone https://github.com/h-roy/nuox.git
cd nuox
python3 -m venv .venv-tutorials
.venv-tutorials/bin/python -m pip install -r tutorials/requirements.txt
.venv-tutorials/bin/python -m pip install --no-deps -e .
.venv-tutorials/bin/python -m ipykernel install --user --name nuox-tutorials --display-name "NUOX tutorials (CPU)"
```

Select **NUOX tutorials (CPU)** in Jupyter or VS Code, restart the kernel, and
**Run All**. The LLM example has its own dependency profile; follow the
[complete local setup](https://github.com/h-roy/nuox/blob/tutorials-v1/tutorials/README.md).
On Windows, use `Scripts/python.exe` instead of `bin/python`.

## Run in Colab

Open a tutorial and select **Open in Colab**. Setup retrieves the versioned
repository and installs its dependency profile automatically. No manual helper
or ZIP uploads are needed. Start with a fresh runtime; if setup updates a package
Colab has already imported, restart the runtime once and run all cells again.

Setup verifies the actual JAX device before the lesson starts. CPU reference
runs do not establish GPU or hosted Colab validation; those require separate
runs in the selected runtime.

## Present the examples

Run the beginner example live. The flow and PINN demos load small bundled
checkpoints and evaluate them. The LLM demo downloads roughly **1 GB** on its
first run and loads the original model plus the saved edit, so prepare that
runtime before a presentation. New questions run through the model; the answers
are not prerecorded text.

Full training writes new outputs under `.runs/` without replacing reference
artifacts. Checkpoints include configuration and provenance, and loaders reject
incompatible settings or damaged files. Keep the notebook with its checkout so
helpers, weights, and NUOX all come from the same version.

## Interpret the results

Inspect loss and constraint error together. Sampled PINN constraints do not
guarantee accuracy throughout the domain. Flow samples need quality checks as
well as velocity residuals. A preserved LLM weight-space direction does not
guarantee unchanged answers: the notebooks retain held-out examples, including
undesired changes. Comparisons illustrate the workflow and its limits.
