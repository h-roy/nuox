"""Execute a tutorial in a fresh kernel of this Python environment.

Usage: python scripts/run_notebook.py tutorials/beginner.ipynb
       python scripts/run_notebook.py tutorials/flow_matching/smile.ipynb --mode train
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path
from time import perf_counter

import nbformat
from jupyter_client import KernelManager
from nbclient import NotebookClient

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.check_tutorials import check_notebook


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("notebook", type=Path)
    parser.add_argument("--mode", choices=("demo", "train"), default="demo")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--timeout", type=int, default=3600, help="Timeout per cell, in seconds.")
    args = parser.parse_args()
    source = args.notebook.resolve()
    output = args.output or ROOT / ".runs" / f"{source.stem}-{args.mode}.ipynb"
    output.parent.mkdir(parents=True, exist_ok=True)
    notebook = nbformat.read(source, as_version=4)
    for cell in notebook.cells:
        if cell.cell_type == "code":
            cell.outputs = []
            cell.execution_count = None
    manager = KernelManager(kernel_name="python3")
    manager.kernel_spec.argv = [sys.executable, "-m", "ipykernel_launcher", "-f", "{connection_file}"]
    environment = dict(os.environ, NUOX_TUTORIAL_MODE=args.mode,
                       MPLBACKEND="module://matplotlib_inline.backend_inline")
    client = NotebookClient(notebook, km=manager, timeout=args.timeout,
                            resources={"metadata": {"path": str(ROOT)}}, allow_errors=False)
    start = perf_counter()
    try:
        client.execute(env=environment)
        failures = check_notebook(notebook)
        if failures:
            raise RuntimeError("\n".join(failures))
    finally:
        nbformat.write(notebook, output)
        client._cleanup_kernel()
    print(f"Executed {source.relative_to(ROOT)} ({args.mode}) in {perf_counter()-start:.1f}s → {output}")


if __name__ == "__main__":
    main()
