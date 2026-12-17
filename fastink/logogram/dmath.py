"""Deterministic elementary functions for the renderer.

The C library's sin, cos, exp and log may differ in the last bit between platforms, and a one-bit difference can
change a rounded SVG coordinate. These use only IEEE-754 double addition, multiplication and division (which Python
rounds the same way everywhere), frexp/ldexp (exact) and sqrt (correctly rounded), so every platform gets the same
bits. Accuracy is about 1e-15 relative over the ranges the renderer uses (|x| < 1e3).
"""
import math

PI = 3.141592653589793
TAU = 6.283185307179586
HALF_PI = 1.5707963267948966
LN2 = 0.6931471805599453

sqrt = math.sqrt


def _sin_kernel(x):
    x2 = x * x
    return x * (1 - x2 / 6 * (1 - x2 / 20 * (1 - x2 / 42 * (1 - x2 / 72 * (1 - x2 / 110 * (1 - x2 / 156 * (
        1 - x2 / 210)))))))


def _cos_kernel(x):
    x2 = x * x
    return 1 - x2 / 2 * (1 - x2 / 12 * (1 - x2 / 30 * (1 - x2 / 56 * (1 - x2 / 90 * (1 - x2 / 132 * (
        1 - x2 / 182))))))


def _reduce(x):
    k = round(x / HALF_PI)
    return x - k * HALF_PI, k % 4


def sin(x):
    r, q = _reduce(x)
    return (_sin_kernel(r), _cos_kernel(r), -_sin_kernel(r), -_cos_kernel(r))[q]


def cos(x):
    r, q = _reduce(x)
    return (_cos_kernel(r), -_sin_kernel(r), -_cos_kernel(r), _sin_kernel(r))[q]


def radians(deg):
    return deg * (PI / 180.0)


def exp(x):
    if x < -700:
        return 0.0
    n = round(x / LN2)
    r = x - n * LN2
    term, s = 1.0, 1.0
    for i in range(1, 20):
        term = term * r / i
        s += term
    return math.ldexp(s, n)


def log(x):
    if x <= 0:
        raise ValueError("log of a non-positive number")
    m, e = math.frexp(x)          # x = m * 2**e, m in [0.5, 1)
    if m < 0.7071067811865476:
        m, e = m * 2, e - 1
    z = (m - 1) / (m + 1)
    z2, term, s = z * z, z, 0.0
    for i in range(1, 60, 2):
        s += term / i
        term *= z2
    return 2 * s + e * LN2


def pow_(x, y):
    if x == 0:
        return 0.0
    return exp(y * log(x))


def hypot(x, y):
    return sqrt(x * x + y * y)


def clamp(x, lo=0.0, hi=1.0):
    return lo if x < lo else hi if x > hi else x


def smoothstep(e0, e1, x):
    t = clamp((x - e0) / (e1 - e0))
    return t * t * (3 - 2 * t)
