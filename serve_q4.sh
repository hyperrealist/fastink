#!/bin/zsh
# Qwen4-35B-A3B (oQ4e) on fastink: OpenAI- and Anthropic-compatible server (fastink/server_q4.py).
#   ./serve_q4.sh                         -> http://127.0.0.1:8080/v1 and /v1/messages
#   ./serve_q4.sh --port 9000 --max-ctx 131072
# --elastic sizes the routed-expert pool per request from the memory available (all resident when it fits).
# --max-ctx caps the K/V rows of both conversation slots together (524,288 is the largest tested).
cd "$(dirname "$0")"
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"   # scripts/q4_run.py runs the module by name
exec .venv-qwen4/bin/python scripts/q4_run.py -m fastink.server_q4 --elastic --max-ctx 524288 "$@"
