"""Independent check of the global optima reported in Table 1.

Uses its own implementation of the binomial-mixture KL objective, scans a
dense (log mu, log b) grid, refines every grid local minimum with
Nelder-Mead, and reports the best and second-best local minima.

Usage:
    python checks/check_global_grid.py               # T in 2 7 20 50 75 100 400
    python checks/check_global_grid.py 35 60         # selected T values
    python checks/check_global_grid.py --rational    # Theorem 4, rational offsets
"""
import sys
import numpy as np
from scipy.optimize import minimize
from scipy.special import gammaln, logsumexp, xlogy


def log_mix(T, lam, a, b, nmax):
    """log P(K = k) for K | n ~ Bin(T, 1 - exp(-(a + b n))), n ~ Poisson(lam)."""
    n = np.arange(nmax + 1.0)
    k = np.arange(T + 1.0)
    lw = -lam + xlogy(n, lam) - gammaln(n + 1)
    x = a + b * n
    lc = gammaln(T + 1) - gammaln(k + 1) - gammaln(T - k + 1)
    with np.errstate(divide='ignore', invalid='ignore'):
        lq = np.where(x[:, None] > 0, np.log(-np.expm1(-x[:, None])), -np.inf)
        lterm = np.where(k[None, :] > 0, k[None, :] * lq, 0.0) - x[:, None] * (T - k[None, :])
    return logsumexp(lw[:, None] + lc[None, :] + lterm, axis=0)


def truth(T, mu0, p0, c):
    b0 = -np.log1p(-p0)
    lam = c * mu0
    return log_mix(T, lam, (1 - c) * mu0 * p0, b0, int(lam + 12 * np.sqrt(lam + 1) + 60))


def kl(T, truth_lp, mu, b):
    lq = log_mix(T, mu, 0.0, b, int(mu + 12 * np.sqrt(mu + 1) + 80))
    return float(np.sum(np.exp(truth_lp) * (truth_lp - lq)))


def local_minima(T, mu0, p0, c, ng=120, keep=12):
    tl = truth(T, mu0, p0, c)
    assert abs(np.exp(tl).sum() - 1) < 1e-10
    lmu = np.linspace(np.log(1e-3), np.log(80), ng)
    lb = np.linspace(np.log(3e-3), np.log(6), ng)
    G = np.array([[kl(T, tl, np.exp(m), np.exp(bb)) for bb in lb] for m in lmu])
    cands = sorted((G[i, j], lmu[i], lb[j]) for i in range(ng) for j in range(ng)
                   if G[i, j] <= G[max(i - 1, 0):i + 2, max(j - 1, 0):j + 2].min())
    out = []
    for _, m, bb in cands[:keep]:
        r = minimize(lambda z: kl(T, tl, np.exp(z[0]), np.exp(z[1])), [m, bb], method='Nelder-Mead',
                     options=dict(xatol=1e-10, fatol=1e-14, maxiter=4000))
        out.append((r.fun, np.exp(r.x[0]), np.exp(r.x[1])))
    return sorted(out)


def table(T_values):
    for h in (0.0, 0.5):
        for T in T_values:
            b0 = 1 - h / np.sqrt(T)
            p0 = -np.expm1(-b0)
            mu0 = 1 + 1 / p0
            res = local_minima(T, mu0, p0, 1 / mu0)
            f, mu, b = res[0]
            line = (f'h={h} T={T:4d} mu0={mu0:.4f} p0={p0:.4f} | best mu={mu:.4f} '
                    f'p={-np.expm1(-b):.4f} KL={max(f, 0):.6f}')
            other = [r for r in res[1:] if abs(r[1] - mu) > 1e-3]
            if other:
                f2, mu2, b2 = other[0]
                line += f' | next local min mu={mu2:.4f} p={-np.expm1(-b2):.4f} KL={f2:.6f}'
            print(line, flush=True)


def rational():
    # Theorem 4: rho = kappa/l gives b -> b0/l and mu -> kappa + l*lambda.
    for lam, kappa, l, b0 in [(0.7, 1, 2, 1.0), (0.5, 2, 1, 0.8)]:
        a = kappa * b0 / l
        p0 = -np.expm1(-b0)
        mu0 = lam + a / p0
        for T in (200, 800):
            f, mu, b = local_minima(T, mu0, p0, lam / mu0, ng=90)[0]
            print(f'rho={kappa}/{l} T={T}: mu={mu:.4f} (limit {kappa + l * lam:.4f}), '
                  f'b={b:.4f} (limit {b0 / l:.4f})', flush=True)


if __name__ == '__main__':
    args = sys.argv[1:]
    if args == ['--rational']:
        rational()
    else:
        table([int(x) for x in args] or [2, 7, 20, 50, 75, 100, 400])
