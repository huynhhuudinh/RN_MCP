# Population likelihood and bias reversal under misspecified closure in the Royle–Nichols model

Reproducibility code for the manuscript of the same title by Huynh Huu Dinh.

The paper studies the Kullback–Leibler projection of a partially shared
(binary $N_c$-mixture) population onto the closed Royle–Nichols model. All
numerical results are **deterministic population-likelihood calculations**:
no field data are used and no sites are simulated.

## Contents

| File | Purpose |
|---|---|
| `reproduce.py` | Evaluates the binomial mixtures, minimizes the population KL objective by multistart L-BFGS-B, writes `results/many_visits.csv`, `results/low_abundance.csv` and `results/finite_visit_bias.pdf` (Figure 1). |
| `verify_cells.py` | Recomputes the KL values at $T = 2, 7, 75, 100, 400$ by high-precision inclusion–exclusion (mpmath) and checks agreement with `results/many_visits.csv` to $10^{-12}$. |
| `checks/check_global_grid.py` | Independent implementation of the objective with a dense grid search over $(\log\mu, \log b)$; confirms that the reported fits are global minima and lists competing local minima. |
| `checks/check_constants.py` | Recomputes the closed-form constants quoted in Theorems 3 and 5 and the Discussion ($p_L$, $t_{1/2}$, the spacing gap, the bound $h<0.881$ used in Table 2, the limit of $c_T$) and the common-truth comparison in Section 6. |
| `results/` | Outputs as reported in the manuscript: `many_visits.csv` (Table 1), `low_abundance.csv` (Section 6, low-abundance check of Theorem 3), `finite_visit_bias.pdf` (Figure 1). |

## Requirements

Python ≥ 3.10 with NumPy, SciPy, Matplotlib and mpmath:

```bash
pip install -r requirements.txt
```

Tested with Python 3.12.3, NumPy 2.2.6, SciPy 1.16.3, Matplotlib 3.10.9, mpmath 1.3.0.

## Usage

```bash
python reproduce.py          # about 5 s on a multicore machine; overwrites results/
python verify_cells.py       # prints T, h and the absolute KL discrepancy
python checks/check_constants.py
python checks/check_global_grid.py              # Table 1 designs, a few minutes
python checks/check_global_grid.py --rational   # rational-offset limits (Theorem 4, Table 2)
```

`reproduce.py` regenerates the CSV files in `results/` bit for bit with the
versions above. The PDF figure differs only in its embedded metadata.

## Notes

- The optimizer reports the lowest objective found by multistart search; it is
  not a certificate of global optimality. `checks/check_global_grid.py`
  provides an independent grid-based check.
- For $T \ge 35$ the objective has a second local minimum near $\mu \approx 4$–$5$;
  the global minimizer switches branch between $T = 50$ and $T = 60$ for $h = 0$,
  and between $T = 60$ and $T = 75$ for $h = 1/2$.
