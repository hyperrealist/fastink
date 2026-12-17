"""Before each E0 process: drop the page cache of the repository's files and ~/.cache
(fastq4.pagecache.drop: msync MS_INVALIDATE on a read-only mapping; nothing is written), so the start gate (25.2 GB
available) is reachable. The model's own pages are dropped again by stack.load."""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))))   # the repository root
from fastq4 import pagecache  # noqa: E402

ps = []
for root in (os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))),
             os.path.expanduser("~/.cache")):
    for d, _, fs in os.walk(root):
        for f in fs:
            p = os.path.join(d, f)
            if os.path.isfile(p) and not os.path.islink(p):
                ps.append(p)
n, b, s = pagecache.drop(ps)
print(f"dropcache: {n} files, {b / 1e9:.1f} GB mapped, {s:.1f} s")
