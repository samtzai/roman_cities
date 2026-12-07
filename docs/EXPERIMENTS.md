# Experiments (DVC pipeline)

`params.yaml` is the only source of parameters; every stage is `python3 -m src.<module>`.

```
download_geodata  prepare_data  make_splits  suspects
                      |             |
                      +----- cv (data x model, leave-one-out) + cv_raw
                                 |
           aggregate -> confidence -> residuals -> figures
                                 |
                              fit_final -> test_stage

robustness only:  make_spatial_splits -> cv_spatial (data x model) -> robustness_spatial
```

## Design

| Factor | Levels |
|---|---|
| Training data | `d0_98` the 98 curated cities (Müller) - `d1_241` all 241 places (98 + 143 new, Xi) |
| Model | `linear` one affine map - `province_pooled` one map per province, ridge-pooled to the global map (`alpha` 20) |
| Post-processing | none - terrain prior (`src/site_prior.py`, fitted on the training places) |
| Evaluation | leave-one-out (every place held out once; deterministic, no seed) |

4 cells x 2 post-processings. Every cell is scored on the same held-out places; the headline set
**E98** is the original 98 cities (comparable across training sets), `Enew` the new places.
Metrics: MAE, median, p90, RMSE, R² of latitude, longitude and of the 2-D position (km), and the
coverage of the per-city radii. Cells are compared with the baseline (linear, 98, no prior) by a
paired Wilcoxon test per city, Holm-corrected over the seven comparisons, with a bootstrap 95 % CI
of the difference.

* Leave-one-out measures how well a **new city in an area with known cities** is placed. It does
  not measure a region with no known places: that is the robustness check below (spatial-block
  CV), which never feeds the best method, the figures or the final model.
* The **best** method is the cell with the lowest leave-one-out MAE on E98 (`selection`): per-
  province maps, 241 places + terrain prior. The **reference** (`reference`) is the simple
  alternative shown next to it: one linear map, 241 places + terrain prior.
* `error_by_type.csv` (and the end of `results_E98.md`) gives the error per place type.
* Anything fitted inside a fold (the map, the inner out-of-fold errors behind the radii, the
  terrain prior) uses only that fold's training places. The only randomness left is the shuffle
  of the inner 5-fold (fixed seed).

## Robustness: spatial-block CV

`make_spatial_splits` clusters the real sites (ETRS89 / UTM 30N km) into `cv.spatial.n_blocks` =
25 k-means blocks (`random_seed`; ~150 km across, 5-23 places); `cv_spatial` runs the same 4
cells x 2 post-processings with every block held out once (`outputs/cv_spatial/<data>/<model>/`);
`robustness_spatial` compares every cell with the baseline exactly like `aggregate` (paired
Wilcoxon per city on E98, Holm over the seven comparisons, bootstrap 95 % CI) and writes
`outputs/reports/spatial/{summary.csv, paired_tests.csv, metrics.json, results_spatial_E98.md}`
with the leave-one-out MAE alongside. The inner 5-fold behind the radii stays random.

Result: baseline 70.0 km (leave-one-out 68.1), best-under-LOO 67.4 km (59.7), reference 67.1 km
(64.7); lowest spatial MAE 67.0 km (per province, 98 cities + prior). No cell is significant
after Holm (all Holm p >= 0.116); the terrain prior gains 2.6-2.9 km (unadjusted p 0.02-0.03),
the per-province maps alone 0.4-0.9 km. 90 % coverage 0.89-0.93.

## Final map and jackknife

Each leave-one-out fold stores the map it fitted (`cv/loo/<data>/<model>/maps.json`). For the
best method:

* the final map is the **mean** of these maps (`src/fit_final.py`, `outputs/final/model.json`);
* the **jackknife spread** `(n-1)/n * sum (x_i - mean)^2` of the corrected position at the nodes
  of Ptolemy's grid is drawn as ~95 % ellipses at true scale in figure 2b (`src/jackknife.py`). For the 98-city
  training set, only the 98 folds that hold out an original city are replicates (the other folds
  fit the identical map).

The jackknife spread is **not** used for the per-city radii: the other leave-one-out maps have
seen the city, so using them would leak. The radii come from a normalised split-conformal
procedure on inner out-of-fold errors (`src/uncertainty.py`).

## Per-city confidence

`src/uncertainty.py` gives each held-out place an 80 % and 90 % radius (larger where the
manuscripts disagree, where the nearest training places fit badly, for new places and uncertain
identifications) and a level (tertiles of the radius). `src/confidence.py` writes
`reports/confidence/city_confidence.csv` (prediction, real site, error, radii, `inside_80`,
`inside_90`, level, suspect flag), the coverage of every cell (`calibration.csv`), the reliability
curve and `metrics.json` (coverage 80 / 90 %, Spearman radius vs error, error per level).

## Conformal ellipses (stages `ellipses`, `ellipse_report`)

The circles score a place by its distance error. `src/ellipses.py` tests the same conformal
recipe with the Mahalanobis distance `sqrt(r' Sigma^-1 r)` of the residual vector `r = (east,
north)` in km, which gives the ellipse `r' Sigma^-1 r <= (q s)^2`. `Sigma` is the second-moment
matrix of the training places' inner out-of-fold residual vectors (the errors the circles use),
in three variants: `global`, `province` (shrunk to the global one with weight `ellipses.kappa`)
and `local` (the `ellipses.k_local` nearest training places, shrunk the same way); `s` is the
circles' difficulty scale (`adaptive: true`) or 1 (plain). `q` is the same finite-sample conformal
quantile. `Sigma` of a calibration place is estimated without it, and a held-out place never
enters its own `Sigma` or `q`. `ellipse_report` compares coverage and area with the circles
(`reports/ellipses/comparison.csv`, `by_province.csv`) and reports the anisotropy of the
leave-one-out residuals, raw Ptolemy errors included (`anisotropy.csv`).

Result for the best method (all 241 places): the residuals are only mildly anisotropic
(eigenvalue ratio 1.3, 95 % interval 1.07-2.04, east RMS 62 km, north RMS 54 km), the ellipses
keep the coverage but do not cut the mean area by the 10 % that the decision rule
(`ellipses.decision`) asks for (area ratio 0.92-1.10 against the adaptive circles), so the
calculator keeps circles. `scripts/empire_ellipse_check.py` is a report-only check on the
Empire residuals.

## Calibration curve (stage `calibration_curve`)

`src/calibration_curve.py` draws the reliability curve of the best method: the same
leave-one-out folds and the same conformal recipe as the circles (`cv`) and the ellipses
(`ellipses`), but the conformal quantile of the inner out-of-fold scores is taken at every level
of `calibration_curve.levels` (0.50-0.99, step 0.01) instead of only 80 / 90 %. A held-out place
counts as covered at level L when its own score is at most that quantile. Outputs:
`outputs/reports/ellipses/calibration_curve.csv` (level x region - circle, ellipse_global,
ellipse_province - with the binomial 95 % band of a calibrated method) and
`calibration_curve.json` (the worst deviation from nominal per region; the 80 / 90 % values are
checked against the `cv` stage). It feeds the reliability panel of the paper figure
`4_calibration`.

## Hispania paper: the 98 curated cities (stages `paper_*`, `src/paper/`)

A self-contained analysis of the classical error ellipse for the paper in *Journal of Cultural
Heritage*. It uses **only the 98 curated cities** (`paper.data: d0_98`; `paper_data` stops unless
the set has `paper.expect_n` places) and never the 143 new places, and rebuilds its own folds on
the 98 (`paper_splits`: leave-one-out, 10-fold x 20 repeats, 10 k-means spatial blocks on UTM km
plus 15 / 20 as sensitivity). Outputs go to `outputs/paper/<stage>/`.

| Stage | Module | What |
|---|---|---|
| `paper_poly_compare` | `poly_compare.py` | polynomial maps of order 1 / 2 / 3 (`PolyMap`, centred `x = lon - 10`, `y = lat - 40`): adj. R2, AIC / BIC per equation and joint (bivariate Gaussian), nested F and joint LRT, MAE under LOO / 10-fold / spatial blocks, Wilcoxon + Holm |
| `paper_assumptions` | `assumptions.py` | order-1 OLS: Rainbow, Harvey-Collier, RESET; Shapiro-Wilk, Jarque-Bera, Mardia, Henze-Zirkler; Breusch-Pagan, White, Goldfeld-Quandt; Ljung-Box, runs test, Durbin-Watson in catalogue / lon / lat order; VIF, condition number; Holm over the battery |
| `paper_spatial` | `spatial_autocorr.py` | Moran's I (kNN 4 / 8 / 12, bands 50 / 100 / 150 km, 9999 permutations), LISA + Benjamini-Hochberg, LM error tests (spreg), semivariogram of the residual vectors + exponential fit, LOO of a GLS map + simple kriging with the covariance refitted in every training fold, kriged at the held-out city's true site (oracle: evidence of spatially structured error) and at its order-1 predicted position (usable for a lost place; no gain on the 98) |
| `paper_influence` | `influence.py` | leverage, Cook, DFBETAS; Huber / Tukey; HC3, pairs bootstrap, jackknife s.e.; LOO without the influential cities in training |
| `paper_ellipses` | `ellipses_cov.py` | the 1σ ellipse: LOO coverage (expected 39.3 %) per Σ variant (global, global x (1 + h0), province, local, spatial blocks) and order; 3σ only as a tail check; axes / azimuth with bootstrap intervals; Box's M across provinces |
| `paper_regions` | `regions.py` | nested-LOO conformal 90 % region (global / local Σ, circle), Gaussian and Student ellipses, calibration curve 0.10-0.99, the same under spatial blocks |
| `paper_ellipse_maps` | `zones.py` | 1σ ellipse + 90 % region at every second node of Ptolemy's grid (zones), clipped to the hull of the 98 (+25 km) on land, orders 1-3 |
| `paper_compare` | `compare_methods.py` | nine transformation families on the same folds (LOO, 10 spatial blocks) and error: mean shift, Hotham's longitude stretch, Marx's scale-and-shift (global and with one shift per province), Helmert similarity, orders 1-3, order 1 + GLS kriging at the true site (oracle) and at the predicted position; BIC, Wilcoxon + Holm against order 1; Hotham's (2026) reported in-sample per-place errors at the same towns (`data/hotham2026_places_hispania.csv`, `scripts/fetch_hotham_places.py`) |
| `paper_knowledge` | `knowledge.py` | 'what Ptolemy knew': zone 1σ area and town LOO error against distance to the coast (`coast_km`), the north-west box and the provinces; azimuth of the zone ellipses against longitude (hypothesis-generating; no road network offline) |
| `paper_outliers` | `outliers.py` | towns outside their 90 % region: deviation from the median residual of the 8 nearest towns, Xi / Omega recension and similar-name (homonym / duplicate) checks |
| `paper_figures` | `src/figures/paper_hispania/` | Figure_1-5 (body: opening, orders, diagnostics, what Ptolemy knew, spatial structure + calibration; Fig. 6, the calculator screenshot, is in the manuscript repo) and Figure_S1-S5 (supplementary), PDF + 600 dpi PNG |
| `paper_tables` | `tables.py` | `Table_*.tex` and `numbers.tex` (macros of every number in the text) |
| `paper_test` | `tests/test_paper*.py` | unit tests and output checks |

`src/paper/site_probability.py` (library, no stage) turns the Mahalanobis distance `d` of any
candidate site into `P = exp(-d^2 / 2)` (1 at the prediction, 0.61 on the 1σ ellipse, 0.011 at
3σ), the geographic-fit criterion of a multi-criteria identification matrix.

Results (98 cities): the order-1 map is the BIC choice (joint BIC 363.9 / 385.8 / 399.8) and has
the lowest spatial-block error (71.5 / 78.5 / 86.3 km); order 3 only wins under LOO (65.7 vs
68.1 km) and its 1σ ellipse over-covers (48 % vs 39.3 %). Order 1: 1σ coverage 38.8 % (LOO),
semi-axes 63.2 x 46.9 km, azimuth 79°, Box's M p = 0.35 (one Σ for the three provinces); the
assumptions hold except RESET³ on latitude (Holm p = 0.024) and Mardia kurtosis (Holm p = 0.010):
tails heavier than Gaussian (3σ covers 95.9 %, binomial p = 0.024), which is why the 90 % region
is conformal (radius 2.24σ, 22 zones, 90.8 % nested-LOO coverage, 88.8 % under spatial blocks).
The residuals keep a weak short-range dependence (Moran lon I = 0.10, p = 0.02; variogram range
~30 km; no LISA cluster after FDR), and GLS + kriging lowers the LOO error to 61.0 km
(Wilcoxon p = 0.003) - unlike the IDW correction of the 241-place pipeline (`residuals`), the
kriging uses an exponential covariance fitted in each training fold.

## Suspect places

`suspects` lists places whose mean out-of-fold error with the global linear map has a robust
z-score (median / MAD) above 3: possible copying errors in the manuscripts or wrong
identifications (e.g. Turmogum, 315 km; ARUNDA, TUDAE, SEGOVIA among the originals). It is a
review list for a human; no experiment trains on cleaned data.

## Residual analysis (stage `residuals`)

`src/residuals.py` answers "is the remaining error near the floor?" for the baseline and the best
method: leave-one-out residual vectors in km (east / north), their magnitude quantiles, the
leave-one-out error of a shift only, the semivariogram and vector Moran's I per 50 km bin (0-400
km, between real sites) with a 999-permutation test, and the leave-one-out error of a local
correction: fit the map on the other places, interpolate their training residuals by inverse
distance (8 nearest within 50 / 100 / 150 km) around the held-out place's predicted position, add
it. The same with neighbours searched around the real site is an oracle upper bound. Outputs:
`outputs/reports/residuals/{metrics.json, variogram.csv, idw.csv, residuals.csv}`. Result:
correlation only below ~50 km (I ~ 0.25, p ~ 0.01), the usable correction loses 2-11 km, the
oracle would gain 6-9 km - the error is close to the floor of a map from Ptolemy's coordinates.

## Tried and dropped

On the way to this pipeline (see the `feat/hispania` history) we evaluated: confident-learning style
cleaning inside each training set (robust z of out-of-fold errors, dropping or Huber
down-weighting, other thresholds, cleanlab) - gains between -4 and +3 km, significant only in one
or two of 56 comparisons, so no robust gain; maps without pooling (they overfit under spatial
CV: +10 to +15 km); the all-Xi edition as input; random repeated 5-fold CV (replaced by
leave-one-out; spatial-block CV is now a robustness-only stage, see above); the hierarchical Bayesian model (`feat/hierarchical-bayes`: best on random CV, worse
on spatial). Polynomials, random forests and neural networks of the original paper overfit under
spatial CV and are not part of this pipeline (branch `feat/clear-figures`).

## Outputs

| Path | Content |
|---|---|
| `outputs/cv/<split>/<data>/<model>/` | `predictions.csv`, `maps.json`, `metrics.json` |
| `outputs/reports/` | `summary.csv`, `paired_tests.csv`, `best.json`, `results_E98.md`, `error_by_type.csv`, `metrics.json`, `error_cdf.csv`, `suspect_places.csv`, `confidence/` |
| `outputs/reports/ellipses/` | circles vs ellipses: `comparison.csv`, `by_province.csv`, `anisotropy.csv`, `metrics.json` |
| `outputs/reports/residuals/` | residual analysis: `metrics.json`, `variogram.csv`, `idw.csv`, `residuals.csv` |
| `outputs/figures/{paper,slides}/` | the figures in journal and slide style (PNG + PDF) |
| `outputs/paper/<stage>/` | Hispania paper (98 cities): `poly_compare/`, `assumptions/`, `spatial/`, `influence/`, `ellipses/`, `regions/`, `ellipse_maps/`, `figures/`, `tables/` |
| `outputs/final/` | `model.json` (for `src/inference.py`), `metrics.json`, `predictions.csv` (in-sample) |

Git versions `dvc.lock` and the small metrics / plot files; cached outputs are ignored.
