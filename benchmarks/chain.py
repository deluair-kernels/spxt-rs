"""Independent NumPy/SciPy within SAR using residual projections."""

from time import perf_counter

import numpy as np
from scipy.optimize import brentq

d = np.loadtxt("panel.csv", delimiter=",", skiprows=1)
n, t = map(int, d[-1, :2])
y, x = d[:, 2].reshape(n, t), d[:, 3].reshape(n, t)
start = perf_counter()
x = x - x.mean(axis=1, keepdims=True)
y = y - y.mean(axis=1, keepdims=True)
w = (np.roll(y, 1, axis=0) + np.roll(y, -1, axis=0)) * 0.5
w[0] = y[1]
w[-1] = y[-2]
xx = np.vdot(x, x)
b0, b1 = np.vdot(x, y) / xx, np.vdot(x, w) / xx
e, f = y - x * b0, w - x * b1
a, b, c = np.vdot(e, e), np.vdot(e, f), np.vdot(f, f)
ev = np.cos(np.pi * np.arange(n) / (n - 1))
rho = brentq(
    lambda r: n * (b - r * c) / (a - 2 * r * b + r * r * c) - np.sum(ev / (1 - r * ev)),
    -1 + 1e-12,
    1 - 1e-12,
    xtol=1e-15,
)
beta = b0 - rho * b1
print((perf_counter() - start) * 1000, beta, rho, n * t)
