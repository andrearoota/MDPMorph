"""Make the harness (cartpole/), cartpole/llm and cartpole/analysis importable from every test."""

import os
import sys

ROOT = os.path.join(os.path.dirname(__file__), "..")
for folder in ("analysis", "llm", ""):
    sys.path.insert(0, os.path.abspath(os.path.join(ROOT, folder)))
