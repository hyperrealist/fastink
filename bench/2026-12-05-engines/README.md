# fastink vs llama.cpp vs mlx-vlm, 2026-12-05

The raw results behind the Speed section of the top-level README and the charts in `docs/charts/`.
M1 Max, 32 GB, macOS 26.7.3, one engine at a time. The method is in the README under "How this was measured".

Re-draw the charts and summary from these files:

    python3 tools/engine_charts.py bench/2026-12-05-engines docs/charts

## Files

Per run (one server start), named by its tag:

- `cmp_<run>.jsonl`: one line per request, written by `tools/engine_compare.py`: test name, prompt
  tokens, time to first token, decode tok/s, reply tokens, start time, and the reply's token ids for the
  temperature-0 output check.
- `mem_<run>.jsonl.gz`: memory once a second during the run (`memwatch.py`): swap used, available, wired,
  compressed, the engine's RSS, free disk, and `killed` if the watchdog stopped the engine.
- `power_<run>.jsonl.gz`: CPU, GPU and DRAM power, GPU clock and temperatures once a second
  (`python -m fastink.telemetry`).
- `summary.json`: what `tools/engine_charts.py` computed from them: medians and ranges per test and
  context length, where each line stopped and why, memory per run, and the output check.
- `llama_bench.txt`: llama.cpp's own `llama-bench` on the same GGUF, flash attention off and on.
- `mlx_vlm_generate.txt`: mlx-vlm's own `mlx_vlm.generate` command on the 1k and 8k prompts.

## Scripts

- `run_engine.sh LABEL TESTS...`: starts one engine configuration, waits until it answers, runs
  `tools/engine_compare.py` with the given tests, then stops the engine and checks that it is gone.
  Refuses to start if another model server is running, memory is under 50% free, or the disk is short.
  The engine commands for every label are in its `case` block.
- `memwatch.py`: the memory sampler and watchdog. It stops the engine if swap grows 3 GB, available memory
  stays under 1 GB for 3 seconds, or free disk falls under 4 GB.
- `memsum.py`: one line per run: peak wired memory, peak RSS, lowest available memory, swap.
- `cli_check.sh`: runs `mlx_vlm.generate` on the same long prompts as `engine_compare.py`.

Tests, as `engine_compare.py` takes them: `agent:3` (the 6 agent turns in `tools/cc_prompts.py`, 3
seeds each), `long:N:SALT` (an N-token slice of mlx-vlm's source, picked by SALT, then a question),
`follow:N:SALT` (the next turn after `long:N:SALT`), `session:N:1` (the replayed session up to N tokens),
`parity` (the temperature-0 prompts for the output check).

## Runs

| Run | Configuration | Tests |
|---|---|---|
| e_fastink | fastink | agent, 1k–60k, follow-ups, parity, session to 58k |
| e_fastink_long | fastink | 96k–200k, follow-ups, session to 200k |
| e_fastink_plain | fastink, `--spec-k 0` | agent, 1k–60k, follow-ups, parity, session to 58k |
| e_llama_plain_32k_r2 | llama.cpp, `-c 32768` | agent, 1k–32k, follow-ups, parity |
| e_llama_plain_64k_r2 | llama.cpp, `-c 65536` | 32k–60k, follow-ups, session |
| e_llama_nocram | llama.cpp, `-c 65536 --cache-ram 0` | 1k–60k, follow-ups, session, parity |
| e_llama_nocram_96k | llama.cpp, `-c 98304 --cache-ram 0` | 96k |
| e_llama_q8_nocram | llama.cpp, `-c 65536 --cache-ram 0`, 8-bit KV | 32k–60k, follow-ups, session |
| e_llama_dspark_nocram | llama.cpp, `-c 32768 --cache-ram 0` + DSpark | agent, 1k–32k, follow-ups, parity |
| e_mlxvlm | mlx-vlm | agent, parity, 1k–60k, follow-ups, session; requests after its first out-of-memory error are dropped |
| e_mlxvlm_short | mlx-vlm | 1k–8k, follow-ups |
| e_mlxvlm_fresh | mlx-vlm | 16k–60k, fresh server |
| e_mlxvlm_sess | mlx-vlm | session |
| e_mlxvlm_ps512 | mlx-vlm, `--prefill-step-size 512` | 8k–60k |
| e_mlxvlm_ps512_long | mlx-vlm, `--prefill-step-size 512` | 96k, 128k |
| e_mlxvlm_apc | mlx-vlm, `APC_ENABLED=1` | 4k and 16k, follow-ups |
| e_mlxvlm_apc512_sess_r2 | mlx-vlm, `APC_ENABLED=1 --prefill-step-size 512` | session |

Runs not listed were discarded. Their results are not used.

- The first runs of `llama_plain_32k`, `llama_plain` (64k) and the mlx-vlm prefix-cache session ran while
  mlx-vlm's on-disk prefix cache was filling the disk. A full disk stops swap from growing, so macOS kills
  processes instead, and memory use then looks better than it is.
- They were re-run as `_r2`. From then on:
  - mlx-vlm's disk cache was capped at 8 GB.
  - Its cache directory was deleted after each run.
  - The watchdog also stopped a run if free disk fell under 4 GB.
