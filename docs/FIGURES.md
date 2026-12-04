# Figures (`python3 -m src.figures`, stage `figures`)

Five plain-language figures in `outputs/figures` (PNG 300 dpi + PDF). Shown methods: the
**baseline** (one linear map, 98 cities), the **recommended** method (one linear map, 241 places +
terrain prior) and the **per-province** comparison (maps per province, pooled, 241 places + terrain
prior); `3_how_good` shows all eight combinations. Errors are always on the 98 curated cities.

| file | what it shows |
|---|---|
| `1_the_problem` | What Ptolemy wrote (his own frame) next to a modern map where his coordinates are only shifted; arrows to the real sites of ten well-known cities. |
| `2_the_correction` | Top: Ptolemy's lat/lon grid warped onto modern Iberia by each method - one grid for a global map, one clipped grid per province (coloured, with outlines) - with an ellipse at every second grid node for the jackknife spread of the map (stable = small, unstable = large; 2 standard errors, drawn twice as large). Bottom: the same grids, faint, with the leave-one-out error of each of the 98 cities (arrow from the prediction to the real site, coloured by error). |
| `3_how_good` | Two bars per method: leave-one-out (a new city in a known area) and spatial blocks (an area with no known cities); R², 90th percentile and `*` for "better than the baseline after Holm correction". |
| `4_confidence` | 90 % circle around the prediction of ten known cities and of every miss (green: real site inside, orange: outside), suspect places ringed; coverage of the 80 / 90 % circles against the promise (leave-one-out and spatial); error of the places of each confidence level. |
| `5_residuals` | (a) vector Moran's I of the leave-one-out residuals per 50 km bin with the 95 % permutation band (baseline and recommended); (b) the recommended method's residual vectors at true scale; (c) average error after a shift only, after the map, after a local IDW correction of the residuals (neighbours around the predicted position) and the oracle (neighbours around the real site). |

All maps are on an equal-area projection (EPSG:3035) and every map panel with arrows, circles or
ellipses has a 200 km scale bar: arrows and circles are drawn at true scale; only the jackknife
ellipses of `2_the_correction` are magnified (x2).

Basemap: ETRS89-LAEA (EPSG:3035), hillshade from the Terrarium DEM, Natural Earth coastline;
province outlines are approximate (dissolved Voronoi cells of the places of each chapter).
`python3 -m src.site_prior download` fetches the geodata once.
