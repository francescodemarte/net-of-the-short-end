# Net of the Short End

Replication files for *Net of the Short End: What Exclusion Identifies about Stock–Bond Comovement at Macroeconomic Announcements* (Francesco De Marte, working paper, December 2026): the comovement of stocks and bonds at macroeconomic announcements net of the source that moves short-rate futures, and how much sixteen years of intraday data can say about it.

## Key Results
- **Sample:** 543 announcement windows between 2010 and 2025 (187 FOMC, 178 CPI, 178 employment reports), in six cells by class of announcement and by the sign of the stock–bond correlation over the preceding quarter.
- **No sign is determined.** After the Holm adjustment the smallest *p*-value for a zero purged covariance is 0.118 in the six cells and 0.061 in the eleven subcells that can be estimated when each cell is split at the zero lower bound.
- **Closest case:** employment releases in the negative regime during the zero lower bound (73 releases over nine years). Purged correlation −0.64, *t* = −3.76 on eight degrees of freedom, unadjusted *p* = 0.0055, set for β\* of [−2.62, −1.09]. Outside those years the purged correlation is −0.02. The split was chosen after earlier results had been seen.
- **Inside against outside the zero lower bound:** the purged correlations differ by −0.62 (standard error 0.21, *p* = 0.009, not adjusted).
- **What the data could detect:** given the estimated standard errors, and depending on the step of the Holm procedure at which a cell is tested, a purged correlation of 0.28 to 0.66 in absolute value would be needed to determine a sign in four cells, 0.65 to 1.03 in a fifth, and more than one, which is impossible, in the sixth even without the adjustment.
- **Width of the sets:** where a set is defined, its endpoints differ by a factor of 2 to 8.

## Methodology
Returns in a window around the announcement follow a factor model with diagonal idiosyncratic variances,

```math
x = A s + u, \qquad \mathrm{Var}(s) = \Omega, \qquad \mathrm{Var}(u) = \Psi \ \text{diagonal},
```

where *x* stacks the equity return, the bond return and the changes in the rates implied by short-rate futures (block *F*). The exclusion is that one direction in the column space of *A* does not load on *F*:

```math
\mathrm{rank}(A_F) = 1 \quad\Longrightarrow\quad A = [\, a \;\; m \,], \qquad a = (a_e, a_b, 0, \ldots, 0)^{T}, \qquad \beta^{*} = \frac{a_e}{a_b}.
```

With the second and third federal funds contracts in *F*, the contribution of the rate-active source to the block of equity and bond is identified by off-diagonal moments only (Spearman's triads), and what remains is the purged block:

```math
\pi_y^2 = \frac{\sigma_{y f_2}\,\sigma_{y f_3}}{\sigma_{f_2 f_3}}, \qquad k = \sigma_{eb} - \pi_e \pi_b, \qquad R_y = \sigma_{yy} - \pi_y^2 .
```

β\* is not point identified, whatever the number of contracts (the Jacobian of the moments has rank deficiency one). Its sign is that of *k* and its absolute value lies in a sharp set:

```math
\mathrm{sgn}(\beta^{*}) = \mathrm{sgn}(k), \qquad \frac{|k|}{R_b} \;\le\; |\beta^{*}| \;\le\; \frac{R_e}{|k|}, \qquad \tilde\eta = \frac{k}{\sqrt{R_e R_b}} .
```

Inference resamples calendar years (2,000 replications), multiplies the bootstrap standard error by √(G/(G−1)) for the small number of years *G*, refers the statistics to a *t* distribution with *G* − 1 degrees of freedom and adjusts for multiplicity with Holm's procedure. An extension adds the two-year Treasury note future to the block *F* and tests the rank-one restriction.

## Results
![Estimated sets for beta*](results/sets_dark.png)

Estimated sets for β\* (baseline). n.d.: the restricted estimator is not defined. No confidence intervals are drawn, because no sign is determined. The version of the paper is `results/sets.pdf`. All tables are in `results/` as CSV and JSON; `results/covariances.csv` holds the covariance matrices of the event windows, from which the baseline estimates can be recomputed without the licensed data.

## Repository
```
data/
  download_data.py     rebuilds the public calendars, checks the licensed inputs
  calendar/            FOMC times, CPI and employment release dates, other scheduled releases, regime labels
  raw/                 one-minute prices (licensed, not in the repository)
src/
  windows.py           event windows, control windows, regime
  panel.py             sample of event and control windows
  zt_windows.py        windows of the two-year future from Databento quotes
  core.py              triads, purged block, identified set
  two_year.py          baseline and extension, year-block bootstrap, Wald test, Holm
  shares.py            shares of variance and tetrad test
  truncation.py        what a rate component built from the short end captures
  estimates.py         every table of the paper
  validation.py        analytic benchmarks and consistency checks
  visualization.py     all figures
notebooks/
  01_build_sample.ipynb    02_estimates.ipynb    03_figure.ipynb    99_validation.ipynb
results/               tables and figure
paper/                 LaTeX source and PDF
```

## Data
The one-minute futures prices (E-mini S&P 500, ten-year Treasury note, federal funds) are from Refinitiv Tick History; the quotes of the two-year Treasury note future are from Databento (CME Globex). Both are licensed and cannot be redistributed, so the repository contains neither prices nor window-level returns. To rebuild the sample, place in `data/raw` the files `ESc1_1min.csv`, `TYc1_1min.csv`, `FFc1_1min.csv`, `FFc2_1min.csv`, `FFc3_1min.csv` (columns `Datetime_UTC`, `PX_LAST`).

The calendars are public: release dates of the Employment Situation and of the CPI from ALFRED (Federal Reserve Bank of St. Louis), FOMC statements and press conferences as timed by the Federal Reserve, and the other scheduled releases used to exclude control windows. The regime labels in `data/calendar/regime_labels.csv` are those of the announcement days of the thesis sample; the remaining days are labelled by `src/panel.py` with the same rule.

The paper is based on my BSc thesis at Bocconi University, supervised by Andrea Beltratti. The event calendar, the inference by year, the split by the zero lower bound and the two-year extension are new to the paper; the calendar differs from the one used in the thesis, so samples and estimates are not comparable with those reported there.

## Replication
```
python data/download_data.py                                    # public calendars, check of data/raw
jupyter nbconvert --execute notebooks/01_build_sample.ipynb     # data/processed/panel.csv
python -m src.zt_windows --zip data/raw/databento/<batch>.zip   # data/processed/zt_windows.csv
jupyter nbconvert --execute notebooks/02_estimates.ipynb        # results/*.csv, results/*.json
jupyter nbconvert --execute notebooks/03_figure.ipynb           # results/sets.pdf, results/sets_dark.png
jupyter nbconvert --execute notebooks/99_validation.ipynb       # checks, no licensed data needed
```
Seeds are fixed in `src/core.py`. The order of the rows in `data/calendar/fomc_calendar.csv` fixes the event identifiers, on which the bootstraps that resample announcements depend.

## Requirements
```
pip install -r requirements.txt
```
Python 3.13. The notebooks add the repository root to the path, so they run from `notebooks/` on any machine.

## Author
Francesco De Marte — Economics & Finance, Università Bocconi

Research interests: quantitative asset pricing, HF factor models

## License
MIT for the code. The paper in `paper/` is © the author.
