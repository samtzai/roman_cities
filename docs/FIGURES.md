# Figures (`python -m src.figures`)

```bash
python -m src.site_prior download     # land + DEM (once)
python -m src.figures download        # Natural Earth 10 m rivers (optional, public domain)
# predictions used by figures 2 and 4 (5 repeats each, ~25 min with the prior)
python -m src.experiments -d muller98 hispania_expanded -m province --post prior \
    --repeats 5 --split random  -o outs/bench/random
python -m src.experiments -d muller98 hispania_expanded -m province --post prior \
    --repeats 5 --split spatial -o outs/bench/spatial
python -m src.figures --bench outs/bench -o figures
```

By default four plain-language figures are drawn (`src/figures_clear.py`), showing only four
methods: Ptolemy's raw coordinates, the **baseline** (one linear map fitted on the 98 curated
cities), the **best** method (one linear map fitted on the 241 places + land/terrain prior: the
lowest spatial-CV error) and **one linear map per province** (`src/province_linear.py`). All errors
are measured on the original 98 cities.

| file | what it shows |
|---|---|
| `1_the_problem` | What Ptolemy wrote (his own frame) next to a modern map where his coordinates are only shifted: arrows to the real sites of ten well-known cities. |
| `2_the_correction` | Held-out (spatial CV) predictions of baseline, best and per-province maps, arrows coloured by error, average error in each title. |
| `3_ptolemy_grid` | Ptolemy's latitude/longitude grid drawn on modern Iberia with one global linear map vs one map per province. |
| `4_how_good` | Average and 90th-percentile held-out error of the four methods, random vs spatial CV. |

`python -m src.figures --all --hbayes outs/hbayes --bench ...` also draws the seven detailed
figures (study area, displacement, residual distortion field, HBayes credible ellipses, copying
errors, model comparison with calibration, error small multiples). ETRS89-LAEA (EPSG:3035),
hillshade from the Terrarium DEM, Natural Earth coastline; PNG (300 dpi) + PDF. Province outlines
are Voronoi regions of the places of each Ptolemaic chapter (approximate). `figures/` is
git-ignored.

## Per-province linear maps

`ProvinceLinear(alpha)` fits `[modern_lat, modern_lon] = [1, ptol_lat, ptol_lon] @ B_p` per
province by least squares, optionally shrinking the slopes towards the global map
(`alpha * ||B_p - B||^2`). Models `province` (`alpha = 0`) and `province_pooled` (`alpha = 20`,
not tuned) in `src.experiments`.

Held-out MAE on the original 98 cities (km, 5 repeats; `p` = paired Wilcoxon vs the baseline):

| method | random | p | spatial | p |
|---|---:|---:|---:|---:|
| baseline: linear [98] | 69.1 | — | 70.8 | — |
| best: linear [241] + prior | 65.1 | <0.001 | **67.6** | 0.011 |
| per province [98] | 67.9 | 0.14 | 81.8 | 0.017 (worse) |
| per province [241] | 62.5 | <0.001 | 81.9 | 0.046 (worse) |
| per province [241] + prior | 60.7 | <0.001 | 81.1 | 0.17 |
| per province, pooled [241] | 62.4 | <0.001 | 72.3 | 0.81 |
| per province, pooled [241] + prior | **60.0** | <0.001 | 71.4 | 0.46 |

Separate province maps interpolate better (random CV) but extrapolate badly when a whole region
is hidden (spatial CV); shrinking them towards the global map recovers most of the spatial loss
but still does not beat the single linear map with the terrain prior.
