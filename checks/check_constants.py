"""Recompute the closed-form constants quoted in the manuscript.

Usage: python checks/check_constants.py
"""
import numpy as np
import mpmath as mp
from scipy.optimize import brentq

mp.mp.dps = 30
e = mp.e


def pi(n):
    """Mass function of 1 + U with U ~ Poisson(1)."""
    return mp.e**-1 / mp.factorial(n - 1)


def log_v(n, m):
    """Log Poisson mass v_n(m)."""
    return -m + n * mp.log(m) - mp.loggamma(n + 1)


# Theorem 5: t_h for h = 1/2
num = mp.nsum(lambda n: pi(n) * n * (n - 1) / (e**n - 1), [1, mp.inf])
den = mp.nsum(lambda n: pi(n) * n**2 / (e**n - 1), [1, mp.inf])
print('t_{1/2}                         =', mp.nstr(0.5 * num / den, 12), '(manuscript: 0.171123)')

# Theorem 5: spacing gap versus local cost; the admissible bound on h is the
# range 0 < h < 0.881 stated after Theorem 5 and in Table 2
gap = e**-1 * (2 - mp.log(4))
print('gap bound exp(-1)(2 - log 4)    =', mp.nstr(gap, 12))
print('h^2/(2(e-1)) at h = 1/2         =', mp.nstr(0.25 / (2 * (e - 1)), 12))
print('admissible h bound              =', mp.nstr(mp.sqrt(2 * (e - 1) * gap), 12), '(manuscript: 0.881)')
for j in (2, 3, 4):
    d = mp.nsum(lambda n: pi(n) * (log_v(n, 2) - log_v(j * n, 2 * j)), [1, mp.inf])
    print(f'A_{j}({2 * j}) - A_1(2)                 =', mp.nstr(d, 12))
# Discussion: limit of c_T in the reversal family
print('limit of c_T                    =', mp.nstr(1 / (1 + 1 / (1 - e**-1)), 12), '(manuscript: 0.3873)')

# Theorem 3: low-abundance example
T, c, p0 = 3, 0.6, 0.5
g = lambda p: (1 - (1 - p)**T) / p
pL = brentq(lambda p: g(p) - (c * g(p0) + (1 - c) * T), 1e-12, 1 - 1e-12)
print(f'p_L (T=3, c=0.6, p0=0.5)        = {pL:.6f} (manuscript: 0.275255)')
print(f'p0/p_L                          = {p0 / pL:.6f} (manuscript: 1.816497)')

# Section 6: common truth at h = 1/2, T = 75 and its two-visit target
T = 75
b0 = 1 - 0.5 / np.sqrt(T)
p0 = -np.expm1(-b0)
mu0 = 1 + 1 / p0
c = 1 / mu0
print(f'common truth (mu0, p0, c)       = ({mu0:.5f}, {p0:.5f}, {c:.5f})')
print(f'two-visit target (mu0/c, c p0)  = ({mu0 / c:.5f}, {c * p0:.5f})')
