"""Compatibility entry point; notebooks use the shared tutorial setup directly."""

from pathlib import Path
import sys


def setup(device="auto"):
    root = Path(__file__).resolve().parents[2]
    sys.path.insert(0, str(root))
    from tutorials._support import setup as shared_setup

    return shared_setup("flow_matching", device=device)
