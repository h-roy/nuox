"""Check that published notebooks are coherent executions with verified checkpoints."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from tutorials._support import load_checkpoint

NOTEBOOKS = (
    "tutorials/beginner.ipynb",
    "tutorials/flow_matching/smile.ipynb",
    "tutorials/pinns_simple/pinns_simple.ipynb",
    "tutorials/pinns/pinns.ipynb",
    "tutorials/llm_editing/llm_editing.ipynb",
)


def check_notebook(notebook):
    errors = []
    count = 0
    for index, cell in enumerate(notebook["cells"]):
        if cell["cell_type"] != "code" or not "".join(cell["source"]).strip():
            continue
        count += 1
        if cell.get("execution_count") != count:
            errors.append(f"cell {index}: expected sequential execution {count}, got {cell.get('execution_count')}")
        for output in cell.get("outputs", []):
            if output["output_type"] == "error":
                errors.append(f"cell {index}: {output.get('ename')}: {output.get('evalue')}")
            if output["output_type"] == "stream":
                message = "".join(output.get("text", []))
                if any(marker in message for marker in ("Traceback (most recent call last)",
                                                        "Jax plugin configuration error", "cuInit(0) failed")):
                    errors.append(f"cell {index}: contains a saved startup failure")
    return errors


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("notebooks", type=Path, nargs="*")
    args = parser.parse_args()
    errors = []
    for path in args.notebooks or [ROOT / path for path in NOTEBOOKS]:
        notebook = json.loads(path.read_text())
        errors.extend(f"{path}: {error}" for error in check_notebook(notebook))
    if not args.notebooks:
        for name in ("flow_matching", "pinns", "pinns_simple", "llm_editing"):
            try:
                load_checkpoint(ROOT / "tutorials" / name / "reference")
            except Exception as error:
                errors.append(f"{name} reference checkpoint: {error}")
    if errors:
        raise SystemExit("\n".join(errors))
    print("Notebook execution checks passed." if args.notebooks
          else "Tutorial executions and reference checkpoint checks passed.")


if __name__ == "__main__":
    main()
