#!/bin/zsh
# Inkling 2 Mini (4-bit MLX) OpenAI-compatible server using the fastink decode engine.
#   ./serve.sh                      -> http://127.0.0.1:8080/v1
#   ./serve.sh --host 0.0.0.0 --port 9000 --max-ctx 32768
cd "$(dirname "$0")"
exec .venv/bin/python -m fastink.server --model models/mlx4 "$@"
