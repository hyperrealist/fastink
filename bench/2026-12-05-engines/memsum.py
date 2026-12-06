import json, sys
label, path = sys.argv[1], sys.argv[2]
rs = [json.loads(l) for l in open(path)]
print(f"{label} memory: peak wired {max(r['wired_gb'] for r in rs):.1f} GB (start {rs[0]['wired_gb']:.1f}), "
      f"peak engine RSS {max(r['engine_rss_gb'] for r in rs):.1f} GB, min avail {min(r['avail_gb'] for r in rs):.1f} GB, "
      f"swap {rs[0]['swap_gb']:.2f} -> max {max(r['swap_gb'] for r in rs):.2f} GB"
      + (" KILLED: " + next(r['killed'] for r in rs if 'killed' in r) if any('killed' in r for r in rs) else ""))
