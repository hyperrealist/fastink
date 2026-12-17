"""fastq4: speed work on Qwen4-35B-A3B over mlx-vlm 0.8.3, patched at run time (no library file changed).

ngram.py    host mirror of the n-gram ids and a row reader for the table on SSD
gate.py     GPU kernel that waits for the host to publish a step's rows
generate.py gated decode: install() patches mlx-vlm so each decode step is committed before its token is known
"""
