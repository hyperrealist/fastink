"""MLX's Metal kernel headers, inlined for mx.fast.metal_kernel (whose prelude pastes utils.h but has no include path).

`inline_headers(["steel/gemm/gemm.h", "quantized_utils.h", "quantized.h"])` returns their text with every
`#include "mlx/backend/metal/kernels/..."` expanded once (each file once, as `#pragma once` would), leaving out
utils.h and everything it includes, which the prelude already has. The headers are the installed MLX's own, so a
kernel built on them does stock's arithmetic.
"""
import os
import re

import mlx.core as mx

ROOT = os.path.join(os.path.dirname(mx.__file__), "include")
ROOT = os.path.normpath(ROOT)
PRE = "mlx/backend/metal/kernels/"
_INC = re.compile(r'^\s*#include\s+"(mlx/backend/metal/kernels/[^"]+)"\s*$')


def _deps(rel, seen):
    if rel in seen:
        return
    seen.add(rel)
    with open(os.path.join(ROOT, rel)) as f:
        for line in f:
            m = _INC.match(line)
            if m:
                _deps(m.group(1), seen)


def inline_headers(files):
    done = set()
    _deps(PRE + "utils.h", done)      # the prelude's
    out = []

    def emit(rel):
        if rel in done:
            return
        done.add(rel)
        with open(os.path.join(ROOT, rel)) as f:
            for line in f:
                m = _INC.match(line)
                if m:
                    emit(m.group(1))
                elif line.strip() == "#pragma once":
                    continue
                else:
                    out.append(line)
        out.append("\n")

    for f in files:
        emit(PRE + f)
    return "".join(out)
