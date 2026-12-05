"""Claude Code-like test prompts (a system prompt, 4 tools, 6 conversations built from mlx-vlm's own
sources) for the speculative-decoding benches, and prefilled_engine() to get an Engine at the end of one.
Run from the repo root (the prompts read files under .venv)."""
SITE = ".venv/lib/python3.12/site-packages/mlx_vlm/"
def numbered(path, a=1, b=None):
    lines = open(SITE + path).read().split("\n")
    b = b or len(lines)
    return "\n".join(f"{i:6d}\t{l}" for i, l in enumerate(lines[a - 1:b], a))

def fn(name, desc, props, req):
    return {"type": "function", "function": {"name": name, "description": desc, "parameters": {
        "type": "object", "properties": {k: {"type": "string", "description": v} for k, v in props.items()},
        "required": req}}}
TOOLS = [
    fn("Read", "Reads a file from the local filesystem. Results are returned using cat -n format.",
       {"file_path": "The absolute path to the file to read"}, ["file_path"]),
    fn("Edit", "Performs exact string replacements in files. old_string must match the file exactly and be unique.",
       {"file_path": "The absolute path to the file to modify", "old_string": "The text to replace",
        "new_string": "The text to replace it with"}, ["file_path", "old_string", "new_string"]),
    fn("Bash", "Executes a bash command and returns its output.",
       {"command": "The command to execute", "description": "Clear, concise description of what this command does"}, ["command"]),
    fn("Grep", "Searches file contents with ripgrep.", {"pattern": "The regex pattern", "path": "Directory to search"}, ["pattern"]),
]
SYS = ("You are an interactive CLI agent that helps users with software engineering tasks. Use the instructions below "
       "and the tools available to you to assist the user. Be concise and direct. When editing files, use the Edit tool "
       "with an old_string copied exactly from the file. Working directory: /home/dev/mlx-vlm")

def read_turn(path, a=1, b=None, cid="c1"):
    return [{"role": "assistant", "content": "", "tool_calls": [{"id": cid, "type": "function", "function": {
        "name": "Read", "arguments": {"file_path": "/home/dev/mlx-vlm/mlx_vlm/" + path}}}]},
            {"role": "tool", "tool_call_id": cid, "content": numbered(path, a, b)}]

PROMPTS = {
    "edit_tool": [{"role": "user", "content": "In mlx_vlm/speculative/dflash.py, _dflash_next_block_size backs off too "
                   "slowly. Change it so the block is halved whenever the recent acceptance rate is below 0.5, and "
                   "grown by 1 (not 2) when acceptance is strong."}] + read_turn("speculative/dflash.py", 1, 120),
    "rewrite_file": [{"role": "user", "content": "Read mlx_vlm/speculative/drafters/compatibility.py."}]
                    + read_turn("speculative/drafters/compatibility.py")
                    + [{"role": "user", "content": "Rewrite the whole file with complete type hints and a docstring on "
                        "every function. Keep the behavior identical. Output the complete file in one code block."}],
    "code_write": [{"role": "user", "content": "Write a Python module lru_ttl.py implementing a thread-safe LRU cache with "
                    "a per-entry TTL, a max size, hit/miss statistics, and a decorator form. Then write pytest tests "
                    "for it. Just output the two files in code blocks."}],
    "explain": [{"role": "user", "content": "Explain how the DFlash round loop works."}]
               + read_turn("speculative/dflash.py", 526, 690)
               + [{"role": "user", "content": "Walk me through it step by step: what happens in one round, and why the "
                   "hidden states are sliced after verification."}],
    "bash_tool": [{"role": "user", "content": "Find every git repository under ~/src and show for each one the current "
                   "branch, whether the working tree is dirty, and how far it is ahead/behind its upstream. Use a "
                   "single shell command."}],
    "prose": [{"role": "user", "content": "Write a 400-word short story about a lighthouse keeper who realizes the "
               "lighthouse beam is answering someone."}],
}



def prompt_ids(tok, name):
    text = tok.apply_chat_template([{"role": "system", "content": SYS}] + PROMPTS[name], tools=TOOLS, tokenize=False,
                                   add_generation_prompt=True, reasoning_effort="medium")
    return tok.encode(text, add_special_tokens=False)


def prefilled_engine(name, max_ctx=8192, reserve=256):
    """Load the model, prefill prompt `name` with mlx-vlm (fp16, 1024-token chunks) and hand the cache to
    a fastink Engine. Returns (lm, tok, eng, ids); eng.pos = len(ids) - 1 (the last id is not fed yet)."""
    import mlx.core as mx
    from mlx_vlm.utils import load
    from fastink import prefill_attn
    from fastink.engine import Engine
    from fastink.prefix_cache import make_cache
    model, proc = load("models/mlx4")
    lm = model.language_model
    tok = proc.tokenizer
    mx.set_cache_limit(2 << 30)
    eng = Engine(lm, max_ctx=max_ctx)
    lm.set_dtype(mx.float16, predicate=lambda d: d == mx.bfloat16)
    prefill_attn.install()
    Lc = type(lm.model.layers[0])
    orig = Lc.__call__
    def layer_call(layer, x, *a, **k):  # evaluate per layer: bounds the prefill memory peak
        out = orig(layer, x, *a, **k)
        if x.shape[1] > 1:
            mx.eval(out)
        return out
    Lc.__call__ = layer_call
    ids = prompt_ids(tok, name)
    cache = make_cache(lm, 8)
    for p in range(0, len(ids) - 1, 1024):
        lm(mx.array([ids[p:min(p + 1024, len(ids) - 1)]]), cache=cache, skip_logits=True)
        mx.eval([c.state for c in cache])
    eng.load_cache(cache, reserve=reserve)
    return lm, tok, eng, ids
