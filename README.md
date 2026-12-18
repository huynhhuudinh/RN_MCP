# When does false closure reverse abundance and detection biases in the Royle–Nichols model?

Reproducibility code (Online Resource 1) for the manuscript of the same title,
submitted to *Metrika*.

**Huynh Huu Dinh** — Faculty of Fundamental Science, Industrial University of Ho Chi Minh City, Vietnam
Correspondence: huynhhuudinh@iuh.edu.vn · ORCID [0000-0001-9762-0203](https://orcid.org/0000-0001-9762-0203)

The manuscript uses population probabilities, with no field records, tests of
closure or Monte Carlo samples. Keep all files together in one directory.
Running the scripts overwrites their corresponding output files, so run them in
a working copy. Tested on Linux with Python 3.12.16. The scripts use no network
access.

## Contents

| File | Purpose | Output |
|---|---|---|
| `certify.py` | Computer-assisted verification of Theorem 9 and Table 1 (standard library only) | `certificate.csv` |
| `coexist.py` | Uniform exclusion on b₀ ∈ [0.94, 0.95] at T = 75 (Section 6) | `coexist.csv` |
| `check_witness.py` | Independent high-precision check of the five reference divergences in Table 1 | `witness_check.csv` |
| `reproduce.py` | Population KL fits for Section 7, Table 2 and Figure 1 | `many_visits.csv`, `low_abundance.csv`, `finite_visit_bias.pdf` |
| `verify_cells.py` | High-precision inclusion–exclusion check of selected KL values | — |
| `fixed_population.py` | Table 3 (λ = a = 1, b₀ = 0.94 for every T) | `fixed_population.csv` |
| `sweep.py` | 47 shared means per design | `sharing.csv` |
| `branches.py` | Two numerical optima followed over 51 shared means | `branches.csv` |
| `figures.py` | Figure 2 | `sharing.pdf` |

## 1. Verification of Theorem 9 and Table 1

From the repository directory, using the standard library only. Assertions must
be on (do not use `python -O`).

```bash
python certify.py
python coexist.py
```

`certify.py` treats the five designs in Table 1 separately. Its finite input
list uses exact integers. Divide the shared mean by 10000 and each of the next
three entries by 1000000 to obtain x = log(μ), b and cutoff A. The truth has
p₀ = 1 − exp(−0.94), μ₀ = 1 + 1/p₀ and c = λ/μ₀. The first witness coordinate is
log abundance, not abundance. Every successful run covers the entire compact
rectangle, without relying on a local optimization.

`certificate.csv` contains the upper bound U on the witness KL, the cutoff A,
the smallest lower bound L across excluded boxes, the variance exclusion
bounds, counts of excluded and retained boxes, and counts of distinct vertices.
All rows must have U < A < L. The last column orders signs by abundance, then
detection. Retaining a box does not assert that it contains an optimum.

`coexist.py` uses `certify.py` to verify the uniform exclusion on [0.94, 0.95]
at 75 visits, with a fixed reference at x = 1.748 and b = 0.330. Interpolation
with a proved curvature bound covers the full interval between the eleven
nodes. `coexist.csv` reports the smallest verified lower bound on the KL
difference from the reference over excluded boxes; this must be positive. The
two fixed endpoint cases at 0.9410 and 0.9412 are strictly inside the larger
interval. The connectedness argument in Section 6 uses both calculations. It
does not isolate a unique switching fraction or establish uniqueness within a
sign region.

The proof calculations use integer interval endpoints on a grid of 10⁻⁸⁵, with
decimal precision 110 for `exp` and `ln`. Python's rounding specification is at
<https://docs.python.org/3.12/library/decimal.html>. The only floating-point
conversions in `coexist.py` are for display after the checks. For a precision
sensitivity check, repeat both scripts in a copy with `N=98` and context
precision 130 in `certify.py`; the two output CSVs agreed exactly in our rerun.
The calculations are computer-assisted, not a proof-assistant formalization.
The analytic reductions and the arithmetic algorithm are in Appendix A of the
manuscript.

## 2. Numerical population calculations

Use a Python environment with the versions in `requirements.txt`.

```bash
python -m pip install -r requirements.txt
export OPENBLAS_NUM_THREADS=1
export OMP_NUM_THREADS=1
python check_witness.py
python reproduce.py
python verify_cells.py
python fixed_population.py
python sweep.py
python branches.py
python figures.py
```

`check_witness.py` independently recomputes all five reference divergences in
Table 1 using direct Poisson sums through n = 189 with 85 decimal digits.
`witness_check.csv` records the results. This is a numerical check at those
points only; the full exclusion uses the separate integer procedures above.

`reproduce.py` regenerates `many_visits.csv`, `low_abundance.csv` and
`finite_visit_bias.pdf` for Section 7, Table 2 and Figure 1. `verify_cells.py`
checks selected KL values by high-precision inclusion–exclusion through
T = 400, with absolute tolerance 1e-12. `fixed_population.py` writes
`fixed_population.csv` for Table 3 using λ = a = 1, b₀ = 0.94 for every T.
These inputs differ slightly from the local perturbation example in Table 2.

`sweep.py` fits the 47 shared means per design in `sharing.csv`. The default
uses seven processes; lower the `Pool` argument on smaller machines.
`branches.py` follows two numerical optima at 51 shared means using different
initial values and writes `branches.csv`. The difference column is the
reversed-fit KL minus the conventional-fit KL. `figures.py` produces
`sharing.pdf` for Figure 2.

All numerical fits use log coordinates and report the best objective among the
starts used. Neither the grid nor a small derivative certifies global
optimality. Only the sign assertions in the proof are certified. Table 4 of the
manuscript summarizes analytic and finite results.
