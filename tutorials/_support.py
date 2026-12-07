"""Shared setup, provenance, and portable checkpoints for the notebooks.

This module deliberately does not import JAX until setup has checked the runtime.
"""

from __future__ import annotations

import hashlib
import importlib
import importlib.metadata as distributions
import json
import os
import platform
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TUTORIALS = {"beginner", "flow_matching", "pinns", "pinns_simple", "llm_editing"}


class TutorialSetupError(RuntimeError):
    """An actionable setup problem, kept short in notebook output."""

    def _render_traceback_(self):
        return [f"Tutorial setup: {self}"]


def _version(name):
    try:
        return distributions.version(name)
    except distributions.PackageNotFoundError:
        return None


def _colab():
    return "google.colab" in sys.modules or bool(os.environ.get("COLAB_RELEASE_TAG"))


def _gpu_available():
    try:
        result = subprocess.run(
            ["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"],
            capture_output=True, text=True, timeout=10,
        )
        return result.returncode == 0 and bool(result.stdout.strip())
    except (OSError, subprocess.TimeoutExpired):
        return False


def _install(arguments):
    result = subprocess.run(
        [sys.executable, "-m", "pip", "install", "--disable-pip-version-check", *arguments],
        stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
    )
    log_dir = ROOT / ".runs"
    log_dir.mkdir(exist_ok=True)
    (log_dir / "setup.log").write_text(result.stdout)
    if result.returncode:
        print(result.stdout)
        raise TutorialSetupError("Installation failed; see the log above and .runs/setup.log.")
    importlib.invalidate_caches()


def _runtime_requirements(profile):
    # Colab owns the notebook server/kernel stack. Only install the lesson's
    # runtime dependencies there; local environments use the complete profile.
    host_packages = {"ipykernel", "ipython", "nbformat", "nbclient", "nbconvert"}
    return [line.strip() for line in profile.read_text().splitlines()
            if line.strip() and not line.startswith("#")
            and line.split("==")[0].lower() not in host_packages]


def setup(tutorial, device="auto", *, install=None):
    """Check a local environment or prepare a fresh Colab runtime; return the repo root.

    Local environments are never silently reinstalled. In Colab, setup installs
    the selected reference profile once. GPU support requires an actual JAX
    device check, not just a successful nvidia-smi command.
    """
    if tutorial not in TUTORIALS:
        raise ValueError(f"Unknown tutorial: {tutorial}")
    if device not in {"auto", "cpu", "gpu"}:
        raise ValueError("device must be 'auto', 'cpu', or 'gpu'")
    if not (3, 11) <= sys.version_info[:2] < (3, 14):
        raise TutorialSetupError("Use Python 3.11–3.13 for the tutorial environments.")
    llm = tutorial == "llm_editing"
    profile = ROOT / "tutorials" / ("requirements-llm.txt" if llm else "requirements.txt")
    wanted = {"jax": "0.8.2", "jaxlib": "0.8.2", "chex": "0.1.91", "numpy": "2.3.5", "scipy": "1.17.0",
              "flax": "0.11.2" if llm else "0.12.2", "optax": "0.2.6" if llm else "0.2.8"}
    if llm:
        wanted.update(easydel="0.2.0.2", transformers="4.57.3")
    if install is None:
        install = _colab()
    hardware_gpu = device != "cpu" and _gpu_available()
    if device == "gpu" and not hardware_gpu:
        raise TutorialSetupError("No NVIDIA GPU is available. Select a Colab GPU runtime or use device='cpu'.")
    compatible_plugin = _version("jax-cuda12-plugin") == "0.8.2"
    if device == "gpu" and not install and not compatible_plugin:
        raise TutorialSetupError("Install jax[cuda12]==0.8.2 in this environment, restart, and run setup again.")
    gpu = hardware_gpu and (install or compatible_plugin)
    backend = "cuda" if gpu else "cpu"
    previous_backend = os.environ.get("JAX_PLATFORMS")
    if "jax" in sys.modules and previous_backend != backend:
        raise TutorialSetupError("Restart the kernel and run the setup cell first to select the device.")
    mismatches = {name: _version(name) for name, value in wanted.items() if _version(name) != value}
    missing = [name for name in ("matplotlib", "IPython", "nbformat") if _version(name) is None]
    cuda_plugins = [name for name in ("jax-cuda12-plugin", "jax-cuda13-plugin") if _version(name)]
    if not install and gpu and "jax-cuda13-plugin" in cuda_plugins:
        raise TutorialSetupError("This kernel mixes CUDA plugin profiles. Use a fresh environment with jax[cuda12]==0.8.2.")
    if install:
        loaded = {name: getattr(sys.modules[name], "__version__", None)
                  for name in wanted if name in sys.modules}
        if mismatches or missing:
            _install(_runtime_requirements(profile) if _colab() else ["-r", str(profile)])
        if llm and _version("torch") is None:
            _install(["torch==2.8.0", "--index-url", "https://download.pytorch.org/whl/cpu"])
        # A fresh Colab CPU runtime can include CUDA wheels despite having no GPU.
        # Removing them is confined to this disposable, explicitly managed runtime.
        conflicting_plugins = (cuda_plugins if not gpu else
                               [name for name in cuda_plugins if name != "jax-cuda12-plugin"])
        if conflicting_plugins:
            if not _colab():
                raise TutorialSetupError("Use a clean virtual environment with one compatible JAX device profile.")
            remove = conflicting_plugins + [name.replace("-plugin", "-pjrt") for name in conflicting_plugins]
            subprocess.run([sys.executable, "-m", "pip", "uninstall", "-y", *remove],
                           check=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
            if "jax" in sys.modules:
                raise TutorialSetupError("Conflicting CUDA plugins were removed. Restart the runtime once, then Run all.")
        if gpu and _version("jax-cuda12-plugin") != "0.8.2":
            _install(["jax[cuda12]==0.8.2"])
        changed = [name for name, old in loaded.items() if old and old != _version(name)]
        if changed:
            raise TutorialSetupError("Dependencies are installed. Restart the runtime once, then Run all.")
    elif mismatches or missing:
        differences = ", ".join(f"{name}={value or 'missing'}" for name, value in mismatches.items())
        raise TutorialSetupError(
            f"This kernel does not match the reference environment ({differences}). "
            f"Create a fresh virtual environment and install -r {profile.relative_to(ROOT)}; "
            "see tutorials/README.md. Select its kernel before Run all."
        )
    elif not gpu and cuda_plugins:
        raise TutorialSetupError(
            "This CPU kernel contains CUDA plugins. Use the clean CPU environment from "
            "tutorials/README.md to avoid CUDA initialization errors."
        )
    os.environ.update(JAX_PLATFORMS=backend, XLA_PYTHON_CLIENT_PREALLOCATE="false")
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    os.environ.setdefault("EASYDEL_AUTO", "0")
    os.environ.setdefault("ENABLE_DISTRIBUTED_INIT", "0")
    import jax

    import nuox
    jax.config.update("jax_enable_x64", tutorial in {"pinns", "pinns_simple"})
    try:
        devices = jax.devices()
        jax.numpy.ones(1).block_until_ready()
    except Exception as error:
        raise TutorialSetupError(f"JAX could not initialize {backend}: {error}") from error
    if gpu and not any(d.platform == "gpu" for d in devices):
        raise TutorialSetupError("JAX did not initialize a GPU. Restart the runtime after installing its CUDA plugin.")
    if Path(nuox.__file__).resolve() != ROOT / "nuox" / "__init__.py":
        raise TutorialSetupError("Another NUOX checkout is already imported. Restart this kernel.")
    precision = "float64" if jax.config.x64_enabled else "float32"
    print(f"Ready · {tutorial} · JAX {jax.__version__} · {devices[0].device_kind} · {precision}")
    return ROOT


def provenance():
    """Record the software and source used for an actual training run."""
    import jax
    try:
        revision = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True, stderr=subprocess.DEVNULL
        ).strip()
        dirty = bool(subprocess.check_output(
            ["git", "status", "--porcelain", "--", "nuox", "tutorials"],
            cwd=ROOT, text=True, stderr=subprocess.DEVNULL,
        ).strip())
    except (OSError, subprocess.CalledProcessError):
        revision = "archive"
        dirty = None
    paths = sorted((ROOT / "nuox").glob("*.py")) + sorted((ROOT / "tutorials").rglob("*.py"))
    notebook_hashes = {}
    for path in sorted((ROOT / "tutorials").rglob("*.ipynb")):
        if any(part.startswith(".") for part in path.relative_to(ROOT).parts):
            continue
        notebook = json.loads(path.read_text())
        code = ["".join(cell["source"]) for cell in notebook["cells"] if cell["cell_type"] == "code"]
        notebook_hashes[str(path.relative_to(ROOT))] = hashlib.sha256(
            json.dumps(code, ensure_ascii=False).encode()).hexdigest()
    return {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "source_revision": revision, "source_worktree_dirty": dirty,
        "python": platform.python_version(),
        "packages": {name: _version(name) for name in
                     ("jax", "jaxlib", "numpy", "scipy", "optax", "flax", "easydel", "transformers")},
        "backend": jax.default_backend(), "device": str(jax.devices()[0]),
        "notebook_code_sha256": notebook_hashes,
        "source_sha256": {str(path.relative_to(ROOT)): hashlib.sha256(path.read_bytes()).hexdigest()
                          for path in paths if not any(part.startswith(".") for part in path.relative_to(ROOT).parts)},
    }


def _jsonable(value):
    if isinstance(value, dict):
        return {str(k): _jsonable(v) for k, v in value.items()}
    if isinstance(value, (tuple, list)):
        return [_jsonable(v) for v in value]
    if hasattr(value, "tolist"):
        return value.tolist()
    if isinstance(value, Path):
        return str(value)
    return value


def save_checkpoint(directory, arrays, *, metadata, history=None):
    """Write portable numeric arrays and their measured provenance together."""
    import numpy as np
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    arrays = {name: np.asarray(value) for name, value in arrays.items()}
    if not arrays or any(value.dtype.kind not in "biufc" or not np.isfinite(value).all()
                         for value in arrays.values()):
        raise ValueError("Checkpoints must contain finite numeric arrays.")
    weights = directory / "weights.npz"
    temporary = directory / "weights.tmp.npz"
    np.savez_compressed(temporary, **arrays)
    temporary.replace(weights)
    manifest = {
        "schema": 1, "weights": "weights.npz",
        "sha256": hashlib.sha256(weights.read_bytes()).hexdigest(),
        "arrays": {name: {"shape": list(value.shape), "dtype": str(value.dtype)} for name, value in arrays.items()},
        "metadata": _jsonable(metadata), "history": _jsonable(history),
    }
    temp_manifest = directory / "manifest.tmp.json"
    temp_manifest.write_text(json.dumps(manifest, indent=2, allow_nan=False) + "\n")
    temp_manifest.replace(directory / "manifest.json")
    return manifest


def load_checkpoint(directory, *, expected=None):
    """Load a verified reference; reject changed settings and damaged weights."""
    import numpy as np
    directory = Path(directory)
    manifest = json.loads((directory / "manifest.json").read_text())
    if manifest.get("schema") != 1 or manifest.get("weights") != "weights.npz":
        raise ValueError("Unsupported tutorial checkpoint format.")
    weights = directory / "weights.npz"
    if hashlib.sha256(weights.read_bytes()).hexdigest() != manifest["sha256"]:
        raise ValueError("Checkpoint checksum mismatch. Restore the reference files from the same checkout.")
    for name, value in (expected or {}).items():
        if manifest["metadata"].get(name) != _jsonable(value):
            raise ValueError(f"Checkpoint setting {name!r} does not match. Use MODE='train' for changed settings.")
    with np.load(weights, allow_pickle=False) as archive:
        arrays = {name: archive[name] for name in archive.files}
    if set(arrays) != set(manifest["arrays"]):
        raise ValueError("Checkpoint array names do not match its manifest.")
    for name, value in arrays.items():
        spec = manifest["arrays"][name]
        if list(value.shape) != spec["shape"] or str(value.dtype) != spec["dtype"]:
            raise ValueError(f"Checkpoint array {name!r} has an incompatible shape or dtype.")
        if value.dtype.kind not in "biufc" or not np.isfinite(value).all():
            raise ValueError(f"Checkpoint array {name!r} is not finite numeric data.")
    return arrays, manifest
