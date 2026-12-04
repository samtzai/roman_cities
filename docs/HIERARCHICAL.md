# Hierarchical Bayesian model (`src/hierarchical.py`)

NumPyro / NUTS. Install with `uv pip install numpyro jax` (or `pip install -e .[bayes]`).

## Model

For every place *i* in Ptolemaic province *p(i)* (Baetica 2.4, Lusitania 2.5, Tarraconensis 2.6):

* **Latent true Ptolemaic position** `z_i` (degrees, flat prior).
* **Observations** = noisy copies of `z_i`, one per available source *s*:
  `madrid / greacus / muller` for the original 98 cities, `omega / xi` (Graßhoff & Defaux) for
  the new places of the expanded dataset (`given` = the dataset column when nothing else exists):

  `o_is ~ (1 - pi_s) N(z_i, sigma_s² I) + pi_s N(z_i, (sigma_s² + tau²) I)`

  `sigma_s` = source-specific copying jitter (1.2' floor + log-normal), `pi_s` = copying-error
  rate of the source (Beta(1, 9)), `tau` = scale of copying errors (log-normal, ~1.5°).
  Identifying assumption: at least one source of every place is a faithful copy.
* **Modern position** (UTM 30N, 100 km units), affine in the latent position with per-province
  partial pooling and a heavy-tailed residual:

  `y_i ~ (1 - rho) N(A_p z_i + b_p, sigma_y² I) + rho N(A_p z_i + b_p, (sigma_y² + kappa²) I)`,
  `A_p = A + s_A eps_A,p`, `b_p = b + s_b eps_b,p` (non-centred, half-normal `s_A`, `s_b`).

  The second residual component absorbs misidentified sites and strong local distortion so
  they are not blamed on copying errors.

`z_i` and all discrete inlier/outlier indicators are **integrated out exactly** (closed-form
2-D Gaussian integral for each of the `2^S x 2` patterns), so NUTS samples only ~40 global
parameters: ~10 s per fit on the 98 cities, 1-2 min on the 241 places (1 chain, 400 + 400).

Held-out places are predicted from their Ptolemaic observations and province only: posterior
predictive samples -> posterior mean, 80 / 90 % credible radii (`cr80_km`, `cr90_km`), the
predictive covariance (`sxx, syy, sxy`, for ellipses) and `p_copy_<source>`.

Ablations: `hbayes_global` (one global affine, no province pooling) and `hbayes_gauss`
(Gaussian copying noise *and* Gaussian residual, i.e. no heavy-tailed terms).

```bash
python -m src.hierarchical -d hispania_expanded -o outs/hbayes      # full fit, 2 chains
python -m src.experiments -d muller98 hispania_expanded -m hbayes --post prior --repeats 5
python -m src.experiments -d hispania_expanded -m hbayes --eval-original98
python -m src.experiments -m hbayes_global hbayes_gauss --repeats 2 --hb-samples 400
```

Outputs of the CLI: `posterior_predictive.csv`, `copy_errors.csv` (per observation:
`p_copy_error`, `p_residual_outlier`), `province_params.csv` (posterior mean / sd / 90 %
interval of `A_p` in km per Ptolemaic degree, `b_p`, rotation), `source_noise.csv`,
`diagnostics.csv` (max R-hat, min ESS, divergences).

## Figures (`python -m src.figures`)

```bash
python -m src.site_prior download     # land + DEM (once)
python -m src.figures download        # Natural Earth 10 m rivers (optional, public domain)
python -m src.figures --hbayes outs/hbayes --bench outs/bench -o figures
```

ETRS89-LAEA (EPSG:3035), hillshade from the Terrarium DEM, Natural Earth coastline and rivers,
graticule, scale bar, north arrow, Okabe-Ito / cividis palettes; PNG (300 dpi) + PDF. The
province outlines are Voronoi regions of the places of each Ptolemaic chapter (no free
province polygons were used). `figures/` is git-ignored (1.5-2.5 MB per PNG); the script stops
with a clear message when `data/external` is missing.

## Results (5-fold CV, held-out error on the original 98 cities, km)

Training set in brackets; 5 repeats for the main runs, 2 for the ablations; `p` = paired
Wilcoxon on per-city errors vs Linear [98] of the same split (`benchmark_table` in
`src/figures.py`).

| model | random MAE | p | spatial MAE | p |
|---|---:|---:|---:|---:|
| Linear [98] | 69.1 | — | 70.8 | — |
| Linear + prior [98] | 66.7 | 0.011 | 68.9 | 0.11 |
| Linear [241] | 67.2 | <0.001 | 69.3 | 0.031 |
| Linear + prior [241] | 65.1 | <0.001 | **67.6** | 0.011 |
| HBayes [98] | 66.5 | 0.046 | 73.6 | 0.68 |
| HBayes + prior [98] | 64.0 | 0.005 | 71.8 | 0.71 |
| HBayes [241] | 62.5 | <0.001 | 73.8 | 0.41 |
| HBayes + prior [241] | **60.1** | <0.001 | 72.5 | 0.77 |
| HBayes, global affine [241] | 68.6 | 0.37 | 71.6 | 0.67 |
| HBayes, no heavy tail [241] | 62.8 | <0.001 | 72.2 | 0.64 |

* The province-pooled affine map is what wins under random CV (global-affine ablation is no
  better than Linear) and also what loses under spatial-block CV: a held-out block removes a
  large part of a province, and its affine map then extrapolates. The heavy tails matter little
  for the MAE but sharpen the median (HBayes spatial median 59-61 km vs 64-65 km for Linear,
  with a worse p90).
* Calibration: 90 % credible radii cover 0.91 (random) / 0.86 (spatial) for [241] and
  0.87 / 0.85 for [98]; conformal radii stay at 0.90-0.91 everywhere. Use conformal radii for
  spatial extrapolation.
* Full fit (`outs/hbayes`, 2 chains x 600 + 600, R-hat <= 1.01, ESS >= 375, 0 divergences):
  copying-error rates madrid 0.23, greacus 0.28, muller 0.05, omega 0.25, xi 0.13;
  tau = 0.53°, sigma_y = 34 km, residual-outlier rate rho = 0.36 (+72 km).
