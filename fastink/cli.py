"""fastink command line.

  fastink prepare all                      download and prepare the Qwen4-35B-A3B model folders (one-off, ~67 GB)
  fastink prepare verify                   check every prepared file against the release manifest
  fastink serve [--port 8080 ...]          the OpenAI- and Anthropic-compatible server (fastink/server_q4.py)
  fastink logogram PROMPT -o logo.png      draw the routing of one forward pass (docs/logogram.md)
  fastink --version

`fastink serve` runs fastink.server_q4 with --elastic --max-ctx 524288 (as serve_q4.sh does in a checkout) and the
two checkpoint fixes of fastq4/compat.py; later options win, e.g. `fastink serve --max-ctx 131072`.
`fastink serve --help` lists the server's options. Model folders: fastq4/paths.py (FASTINK_MODELS, FASTINK_HOME).
"""
import sys

SERVE_DEFAULTS = ("--elastic", "--max-ctx", "524288")
COMMANDS = ("serve", "prepare", "logogram")


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    if not argv or argv[0] in ("-h", "--help", "help"):
        sys.stdout.write(__doc__)
        return 0 if argv else 2
    cmd, rest = argv[0], argv[1:]
    if cmd in ("-V", "--version", "version"):
        from . import __version__
        print(f"fastink {__version__}")
        return 0
    if cmd == "prepare":
        from fastq4 import prepare
        return prepare.main(rest)
    if cmd == "serve":
        from fastq4 import compat
        compat.apply()                   # before the server module, the order scripts/q4_run.py runs them in
        from . import server_q4
        server_q4.main([*SERVE_DEFAULTS, *rest])
        return 0
    if cmd == "logogram":
        drawing_only = any(a in ("-h", "--help") or a == "--from" or a.startswith("--from=") for a in rest)
        if not drawing_only:             # a capture runs the model
            from fastq4 import compat
            compat.apply()
        from .logogram import cli
        return cli.main(rest)
    sys.stderr.write(f"fastink: unknown command {cmd!r} (one of {', '.join(COMMANDS)}, or --version)\n")
    sys.stderr.write(__doc__)
    return 2
