"""The three C helpers (offload_io.c, offload2_io.c, rowread.c): compiled with clang on first use, loaded with ctypes.

In a checkout the library sits next to its source as _<name>.dylib and is rebuilt when the source is newer
(scripts/build_native.sh builds the same files with the same flags). An installed package does not write into its
own folder: the library goes to paths.cache("native") under a name carrying the source's SHA-256 prefix, so a changed
source builds a new library. Needs the Xcode command line tools.
"""
import hashlib
import os
import subprocess

from . import paths

FLAGS = ("-O2", "-Wall", "-Werror", "-shared", "-fPIC")


def library(name):
    """Path of the compiled library for fastq4/<name>.c, building it first if needed."""
    src = os.path.join(paths.PKG, f"{name}.c")
    if paths.CHECKOUT:
        lib = os.path.join(paths.PKG, f"_{name}.dylib")
        if os.path.exists(lib) and os.path.getmtime(lib) >= os.path.getmtime(src):
            return lib
    else:
        with open(src, "rb") as f:
            digest = hashlib.sha256(f.read()).hexdigest()[:16]
        lib = os.path.join(paths.cache("native"), f"_{name}-{digest}.dylib")
        if os.path.exists(lib):
            return lib
        os.makedirs(os.path.dirname(lib), exist_ok=True)
    tmp = f"{lib}.{os.getpid()}.tmp"
    try:
        subprocess.run(["clang", *FLAGS, "-o", tmp, src], check=True)
    except FileNotFoundError as e:
        raise RuntimeError("fastq4 compiles three small C helpers with clang: install the Xcode command line tools "
                           "(xcode-select --install)") from e
    os.replace(tmp, lib)
    return lib
