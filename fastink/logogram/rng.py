"""Seeded pseudo-random numbers for the renderer (splitmix64), keyed by the fingerprint's routing digest.

Every element draws from its own named stream (`root.sub("tendril", layer, expert)`), so changing how one element
uses randomness never shifts the numbers another element gets.
"""
import hashlib

_MASK = (1 << 64) - 1


class Rng:
    def __init__(self, key: bytes):
        self._key = key
        self._s = int.from_bytes(hashlib.sha256(key).digest()[:8], "big")

    def sub(self, *names) -> "Rng":
        return Rng(self._key + b"/" + "/".join(str(n) for n in names).encode())

    def u64(self) -> int:
        self._s = (self._s + 0x9E3779B97F4A7C15) & _MASK
        z = self._s
        z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & _MASK
        z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & _MASK
        return z ^ (z >> 31)

    def random(self) -> float:
        return (self.u64() >> 11) / 9007199254740992.0

    def uniform(self, a: float, b: float) -> float:
        return a + (b - a) * self.random()

    def sign(self) -> int:
        return 1 if self.u64() & 1 else -1
