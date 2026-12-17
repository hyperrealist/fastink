#!/bin/zsh
# Build fastq4's three C helpers (pread-based expert and n-gram row readers) with the flags the engine uses when it
# builds them itself on first use (fastq4/offload.py, offload2.py, rowread.py: rebuilt when the .c is newer).
# Needs the Xcode command line tools (xcode-select --install). Run from anywhere.
set -e
cd "${0:A:h}/../fastq4"
if ! command -v clang >/dev/null; then
  echo "clang not found: install the Xcode command line tools (xcode-select --install)" >&2
  exit 1
fi
for pair in offload_io:_offload_io offload2_io:_offload2_io rowread:_rowread; do
  src=${pair%%:*}.c; lib=${pair##*:}.dylib
  clang -O2 -Wall -Werror -shared -fPIC -o $lib.tmp $src
  mv $lib.tmp $lib
  echo "built fastq4/$lib"
done
