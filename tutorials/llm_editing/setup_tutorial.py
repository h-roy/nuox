"""Compatibility entry point for the shared tutorial setup."""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tutorials._support import setup as _setup


def setup(device="auto"):
    return _setup("llm_editing", device=device)
