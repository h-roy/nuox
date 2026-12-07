"""MkDocs hook: render saved notebook outputs, without executing training."""

from __future__ import annotations

import re
import sys
from pathlib import Path

import nbformat
from nbconvert import MarkdownExporter
from traitlets.config import Config

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.check_tutorials import NOTEBOOKS, check_notebook
from tutorials._support import load_checkpoint

SLUGS = ("beginner", "flow-matching", "pinns-simple", "pinns", "llm-editing")


def _notebook_links(text, source):
    destinations = {(ROOT / path).resolve(): slug + ".md" for path, slug in zip(NOTEBOOKS, SLUGS)}

    def replace(match):
        target, anchor = match.group(1), match.group(2) or ""
        if "://" in target:
            return match.group(0)
        destination = (source.parent / target).resolve()
        if destination not in destinations:
            raise ValueError(f"Unknown linked tutorial in {source}: {target}")
        return f"]({destinations[destination]}{anchor})"

    return re.sub(r"\]\(([^)]+\.ipynb)(#[^)]*)?\)", replace, text)


def _pinn_comparison(output_dir):
    versions = {}
    for name in ("pinns_simple", "pinns"):
        _, manifest = load_checkpoint(ROOT / "tutorials" / name / "reference")
        if not manifest["metadata"].get("complete_training_run"):
            raise RuntimeError(f"Cannot publish an incomplete {name} reference.")
        versions[name] = manifest["metadata"]
    lines = [
        "# Compare the PINN tutorials", "",
        "Both versions remain available. The simple example teaches the direct Optax composition; "
        "the original demonstrates a more involved constrained PDE solver. They solve different "
        "PDE speeds and use different training recipes, so their errors are not an isolated optimizer benchmark.", "",
        "| | [Simple PINN](pinns-simple.md) | [Original PINN](pinns.md) |",
        "| --- | --- | --- |",
        "| Transport speed | 1 | 30 |",
        "| Network | Two width-32 hidden layers; 1,185 parameters | Four width-50 hidden layers; 7,851 parameters |",
        "| NUOX training | Direct Adam → NUOX → learning-rate scale | Boundary prefit, Gauss–Newton curriculum, feasibility refinement |",
        "| Default mode | Load weights and evaluate live | Load weights and evaluate live |", "",
        "The following values come directly from the bundled, validated checkpoints. "
        "Times are recorded CPU training times including compilation; "
        "the original experiment additionally has a shared boundary prefit.", "",
        "| Measurement | Simple NUOX | Simple penalty PINN | Original NUOX | Original penalty PINN |",
        "| --- | ---: | ---: | ---: | ---: |",
    ]
    columns = [(versions[version], method) for version in ("pinns_simple", "pinns")
               for method in ("NUOX", "Penalty PINN")]
    times = [f"{metadata['training_seconds'][method]:.1f}" for metadata, method in columns]
    lines.append("| Training seconds | " + " | ".join(times) + " |")
    for label, key in (("Field RMSE", "rmse"), ("PDE RMS", "pde_rms"),
                       ("Initial-condition RMS", "ic_rms"), ("Maximum initial-condition error", "ic_max"),
                       ("Periodic RMS", "periodic_rms")):
        values = [f"{metadata['metrics'][method][key]:.4g}" for metadata, method in columns]
        lines.append(f"| {label} | " + " | ".join(values) + " |")
    lines += ["", "Inspect task accuracy and constraint preservation together. "
              "The notebook pages show the live evaluation, training histories, and numerical tradeoffs. "
              "GPU and hosted Colab timings have not been measured.", ""]
    (output_dir / "pinn-comparison.md").write_text("\n".join(lines))


def on_pre_build(config, **kwargs):
    output_dir = Path(config["docs_dir"]) / "generated"
    output_dir.mkdir(parents=True, exist_ok=True)
    exporter_config = Config()
    exporter_config.TagRemovePreprocessor.enabled = True
    exporter_config.TagRemovePreprocessor.remove_input_tags = {"hide-input"}
    exporter = MarkdownExporter(config=exporter_config, exclude_input_prompt=True,
                                exclude_output_prompt=True)
    for relative, slug in zip(NOTEBOOKS, SLUGS):
        notebook = nbformat.read(ROOT / relative, as_version=4)
        failures = check_notebook(notebook)
        if failures:
            raise RuntimeError(f"Cannot publish {relative}: " + "; ".join(failures))
        for cell in notebook.cells:
            if cell.cell_type == "markdown":
                cell.source = _notebook_links(cell.source, ROOT / relative)
        resources = {"unique_key": slug, "output_files_dir": f"{slug}_files"}
        markdown, resources = exporter.from_notebook_node(notebook, resources=resources)
        # Dense scientific figures remain readable at their original resolution.
        markdown = re.sub(r"!\[([^]]*)\]\(([^)]+\.png)\)",
                          lambda match: f"[{match.group(0)}]({match.group(2)})", markdown)
        # Notebook HTML tables/plots remain intact; normalize display math for MkDocs.
        markdown = markdown.replace("\\[", "$$").replace("\\]", "$$")
        github = f"https://github.com/h-roy/nuox/blob/tutorials-v1/{relative}"
        colab = f"https://colab.research.google.com/github/h-roy/nuox/blob/tutorials-v1/{relative}"
        links = (f"[Open in Colab]({colab}) · [Notebook on GitHub]({github}) · "
                 "[Run locally](../tutorials.md#run-locally)\n\n"
                 "These are saved outputs from a verified run. Open the notebook to run the example yourself.\n\n")
        (output_dir / f"{slug}.md").write_text(links + markdown)
        for filename, data in resources.get("outputs", {}).items():
            path = output_dir / filename
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(data)
    _pinn_comparison(output_dir)
