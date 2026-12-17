"""Prepare the model folders fastq4 reads (a checkout's entry point for fastq4/prepare.py; see its docstring).

    .venv-qwen4/bin/python scripts/prepare_qwen4.py all       # = fastink prepare all
    .venv-qwen4/bin/python scripts/prepare_qwen4.py verify    # every output against fastq4/qwen4_manifest.json
"""
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from fastq4 import prepare  # noqa: E402

if __name__ == "__main__":
    sys.exit(prepare.main())
