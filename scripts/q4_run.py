"""Launcher: run a script or module from mlx-vlm 0.8.3 with two fixes it needs for this checkpoint.

usage: .venv-qwen4/bin/python scripts/q4_run.py (SCRIPT | -m MODULE) [ARGS...]

The two fixes (the tokenizer's xgrammar import, the MTP drafter's target check) live in fastq4/compat.py, which says
what each does and why; the installed `fastink` command applies the same function.
"""
import os
import runpy
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from fastq4 import compat  # noqa: E402

compat.apply()

if sys.argv[1] == "-m":
    mod = sys.argv[2]
    sys.argv = [mod] + sys.argv[3:]
    runpy.run_module(mod, run_name="__main__", alter_sys=True)
else:
    path = sys.argv[1]
    sys.argv = sys.argv[1:]
    runpy.run_path(path, run_name="__main__")
