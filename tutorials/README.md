# Run the NUOX tutorials

Start with [the beginner notebook](beginner.ipynb). It fits three numbers while
enforcing their sum, trains in seconds on CPU, and shows the complete NUOX loop.

The advanced notebooks start with `MODE = "demo"`: they load verified reference
weights and generate new predictions. Their training histories are recorded
results, labeled separately from live inference. Set `MODE = "train"` and restart
the kernel to train from scratch. New checkpoints go to `.runs/`; the bundled
reference weights are never overwritten by a normal run.

| Notebook | Demo behavior | Full training |
| --- | --- | --- |
| [Beginner](beginner.ipynb) | Trains the small constrained fit live. | Same short run. |
| [Flow matching](flow_matching/smile.ipynb) | Loads teacher/student weights; generates samples live. | Trains the teacher, creates trajectories, then trains the student. |
| [Simple PINN](pinns_simple/pinns_simple.ipynb) | Evaluates the saved small networks. | Direct Adam and NUOX on a small advection problem. |
| [Original PINN](pinns/pinns.ipynb) | Evaluates the saved original experiment. | Boundary prefit, curriculum, and feasibility refinement. |
| [LLM editing](llm_editing/llm_editing.ipynb) | Loads Qwen and the saved edit; answers new questions live. | Relearns the edit from the original matrix. |

## Local Jupyter or VS Code

Use Python 3.11–3.13. Create a dedicated CPU environment from the repository root:

```bash
python3 -m venv .venv-tutorials
.venv-tutorials/bin/python -m pip install -r tutorials/requirements.txt
.venv-tutorials/bin/python -m pip install --no-deps -e .
.venv-tutorials/bin/python -m ipykernel install --user --name nuox-tutorials --display-name "NUOX tutorials (CPU)"
```

Select **NUOX tutorials (CPU)** in the notebook's kernel picker, restart the
kernel, then **Run All**. Open notebooks inside this checkout, keeping their
helpers and data together. VS Code can also select `.venv-tutorials/bin/python`
directly. On Windows, use the environment's `Scripts/python.exe` path.

The LLM tutorial needs a separate environment because EasyDeL requires a
different Flax version:

```bash
python3 -m venv .venv-tutorials-llm
.venv-tutorials-llm/bin/python -m pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cpu
.venv-tutorials-llm/bin/python -m pip install -r tutorials/requirements-llm.txt
.venv-tutorials-llm/bin/python -m pip install --no-deps -e .
.venv-tutorials-llm/bin/python -m ipykernel install --user --name nuox-llm --display-name "NUOX LLM (CPU)"
```

Its first run downloads roughly **1 GB** of Qwen weights, then converts the model
to float32 in memory. Allow several GB of free RAM. Demo mode skips the 500
training updates, but still loads the real model and compiles inference. Later
runs reuse the Hugging Face cache. Short city-answer prompts are the quickest
live demonstration; free-form questions take longer on CPU.

## Colab

Use the **Open in Colab** link on a tutorial's documentation page. The first cell
downloads the versioned checkout, including helpers and reference weights; no
ZIP upload is required. Run it in a fresh runtime. If dependencies already
imported by Colab need updating, setup asks for one runtime restart before
**Run All**. Choose the CPU or GPU runtime before running setup.

Local CPU execution is the reference validation environment. Colab uses the
same bootstrap and dependency profiles; hosted Colab and GPU execution need
separate hardware validation and are not implied by a local CPU run.

## Optional NVIDIA GPU

In a dedicated local environment, install `jax[cuda12]==0.8.2` after its profile,
then restart the kernel. Setup selects an available GPU and verifies that JAX
can execute on it. In Colab, choose a GPU runtime before setup; its CUDA package
is installed automatically. PINNs retain float64, whose performance depends on
the GPU. GPU timings are reported only after an actual hardware run.

For CPU execution, use a CPU-only environment. Setting `JAX_PLATFORMS=cpu` alone
does not prevent installed, incompatible CUDA plugins from emitting startup
errors in this JAX version. Setup checks this before starting the lesson and
never removes plugins from a local user's environment.

## Reproduce and inspect outputs

The runner uses a fresh kernel from the Python interpreter you invoke:

```bash
.venv-tutorials/bin/python scripts/run_notebook.py tutorials/beginner.ipynb
.venv-tutorials/bin/python scripts/run_notebook.py tutorials/flow_matching/smile.ipynb --mode train
.venv-tutorials-llm/bin/python scripts/run_notebook.py tutorials/llm_editing/llm_editing.ipynb
python scripts/check_tutorials.py
```

Executed notebooks are written under `.runs/`. A failed run keeps its diagnostic
outputs there; it does not replace the published notebook. Reference manifests
record shapes, checksums, configuration, source versions, and the real training
history. Changing the edit or model settings requires training a matching
checkpoint. Changing a sampling control or a question works in demo mode.
