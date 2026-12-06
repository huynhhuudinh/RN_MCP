"""Reproduce the manuscript's population KL calculations, CSV files and figure.
Run with Python 3, NumPy, SciPy and Matplotlib. Outputs are written to results/.
"""
from pathlib import Path
import csv
import itertools
import numpy as np
from scipy.optimize import minimize
from scipy.special import gammaln, logsumexp
from scipy.stats import poisson
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent
OUT = ROOT / 'results'
T_VALUES = [2, 3, 5, 7, 12, 20, 35, 50, 75, 100, 200, 400]
BOUNDS = np.log([[1e-5, 80.0], [0.003, 6.0]])
TAIL = 1e-16


class BinomialMixture:
    def __init__(self, visits):
        self.t = visits
        self.k = np.arange(visits + 1)
        self.binom_coef = (gammaln(visits + 1) - gammaln(self.k + 1)
                           - gammaln(visits - self.k + 1))

    def evaluate(self, mean, b, offset=0., gradient=False, extra=0):
        # The extra terms guard against a rare binary cell being dominated by
        # a component far into the marginal Poisson tail.
        max_n = int(poisson.isf(TAIL, mean)) + 12 + extra
        n = np.arange(max_n + 1, dtype=float)
        x = offset + b * n
        positive = x > 0
        w = -mean + n * np.log(mean) - gammaln(n + 1)
        joint = np.full((len(n), len(self.k)), -np.inf)
        xp = x[positive, None]
        log_q = np.log(-np.expm1(-xp))
        joint[positive] = (w[positive, None] + self.binom_coef
                           + log_q * self.k - xp * (self.t - self.k))
        if not positive[0]:
            joint[0, 0] = w[0]
        mass = logsumexp(joint, axis=0)
        if not gradient:
            return mass
        posterior = np.exp(joint - mass)
        score_mu = (n - mean) @ posterior
        odds = np.exp(-xp) / (-np.expm1(-xp))
        db = b * n[positive, None] * (self.k * odds - (self.t - self.k))
        score_b = np.sum(posterior[positive] * db, axis=0)
        return mass, np.stack([score_mu, score_b])


def fit(t, true_mu, p0, c):
    dist = BinomialMixture(t)
    b0 = -np.log1p(-p0)
    a = (1 - c) * true_mu * p0
    true_log = dist.evaluate(c * true_mu, b0, a)
    weights = np.exp(true_log)
    assert abs(weights.sum() - 1) < 2e-12

    def objective(v, extra=0):
        mass, score = dist.evaluate(*np.exp(v), gradient=True, extra=extra)
        return weights @ (true_log - mass), -(score @ weights)

    pair_mu = true_mu / c
    starts = [(pair_mu, -np.log1p(-c * p0)), (true_mu, b0)]
    starts += list(itertools.product(
        [true_mu * x for x in (0.4, 1.5, 4.)],
        [b0 * x for x in (.16, .48, 1.1)]))
    starts += [(j * (1 + c * true_mu), b0 / j) for j in (1, 2, 3, 5, 8)]
    opts = dict(method='L-BFGS-B', jac=True, bounds=BOUNDS,
                options=dict(ftol=1e-15, gtol=3e-10, maxiter=350, maxls=40))
    results = [minimize(objective, np.clip(np.log(st), BOUNDS[:, 0], BOUNDS[:, 1]),
                        **opts) for st in starts]
    best = min(results, key=lambda r: r.fun)
    refined = minimize(lambda v: objective(v, extra=40), best.x, **opts)
    mu, b = np.exp(refined.x)
    assert np.max(np.abs(refined.jac)) < 2e-6
    assert abs(best.fun-refined.fun) < 2e-10
    assert abs(np.exp(refined.x[0]-best.x[0])-1) < 2e-5
    return dict(T=t, mu0=true_mu, p0=p0, c=c, mu=mu, p=-np.expm1(-b),
                mu_ratio=mu/true_mu, p_ratio=-np.expm1(-b)/p0,
                kl=max(0., refined.fun), grad_norm=np.max(np.abs(refined.jac)))


def save_csv(name, rows):
    OUT.mkdir(exist_ok=True)
    with (OUT/name).open('w', newline='') as f:
        out = csv.DictWriter(f, fieldnames=list(rows[0]))
        out.writeheader()
        out.writerows(rows)


def main():
    all_rows = []
    for h in [0., .5]:
        for t in T_VALUES:
            p0 = -np.expm1(-(1-h/np.sqrt(t)))
            mu0 = 1+1/p0
            row = dict(h=h, **fit(t, mu0, p0, 1/mu0))
            all_rows.append(row)
            print(h, t, row['mu'], row['p'], row['kl'], flush=True)
    save_csv('many_visits.csv', all_rows)
    small = [fit(3, mu0, .5, .6) for mu0 in (.1, .01, .001)]
    save_csv('low_abundance.csv', small)
    plot_fits(all_rows)


def plot_fits(all_rows):
    fig, axs = plt.subplots(2, 1, figsize=(6.6, 5.25), sharex=True)
    for h, color, marker, label in [
            (0., '#17606a', 'o', 'Fixed parameters'),
            (.5, '#a6442c', 's', 'Local perturbation')]:
        rows = [r for r in all_rows if r['h'] == h]
        for ax, key in zip(axs, ['mu_ratio', 'p_ratio']):
            ax.plot(T_VALUES, [r[key] for r in rows], color=color, marker=marker,
                    markersize=4, linewidth=1.4, label=label)
    zoom = axs[1].inset_axes([.115, .42, .35, .36])
    for h, color, marker in [(0., '#17606a', 'o'), (.5, '#a6442c', 's')]:
        subset = [r for r in all_rows if r['h'] == h and r['T'] >= 75]
        zoom.plot([r['T'] for r in subset], [r['p_ratio'] for r in subset],
                  color=color, marker=marker, markersize=3, linewidth=1)
    zoom.axhline(1, color='#343434', ls=':', lw=1)
    zoom.set_xscale('log')
    zoom.set_xticks([75, 400], ['75', '400'])
    zoom.minorticks_off()
    zoom.set_yticks([.99, 1.00, 1.02])
    zoom.tick_params(labelsize=7, pad=1, length=2)
    zoom.set_title('75–400 visits', fontsize=8, pad=1)
    zoom.spines[['right','top']].set_visible(False)
    axs[0].set_ylabel('Fitted / true abundance')
    axs[1].set_ylabel('Fitted / true detection')
    axs[1].set_xlabel('Number of visits per site')
    for ax in axs:
        ax.axhline(1., color='#343434', ls=':', lw=1.1)
        ax.spines[['right','top']].set_visible(False)
        ax.set_xscale('log')
        ax.grid(axis='y', alpha=.16)
    axs[0].legend(frameon=False, fontsize=9)
    ticks=[2, 5, 12, 35, 75, 200, 400]
    axs[1].set_xticks(ticks, [str(x) for x in ticks])
    fig.tight_layout()
    OUT.mkdir(exist_ok=True)
    fig.savefig(OUT/'finite_visit_bias.pdf', bbox_inches='tight')
    plt.close(fig)


if __name__ == '__main__':
    main()
