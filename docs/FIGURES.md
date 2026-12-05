# Figures (`python3 -m src.figures`, stage `figures`)

Seven plain-language figures in `outputs/figures/slides` (PNG 300 dpi + PDF) and the same
figures, except `5_residuals`, as journal artwork in `outputs/figures/paper` (see *Two styles*
below). Shown methods (from
`outputs/reports/best.json`): the **baseline** (one linear map, 98 cities), the **reference** (one
linear map for all Hispania, 241 places + terrain prior) and the **best** method (lowest
leave-one-out error: per-province maps, 241 places + terrain prior); `3_how_good` shows all eight
combinations. Errors are always leave-one-out and measured on the 98 curated cities.

| file | what it shows |
|---|---|
| `0_the_data` | Every place at its real site, one marker and colour per type (city, river mouth, cape, port); filled = one of the 98 curated cities, hollow = added; islands and duplicates (not used) as grey crosses; counts in the legend. |
| `1_the_problem` | What Ptolemy wrote (his own frame) next to a modern map where his coordinates are only shifted; arrows to the real sites of ten well-known cities. |
| `2_the_correction` | One panel per method in the style of figure 1b: leave-one-out prediction of every place (hollow orange), real sites (grey), the same ten cities highlighted with an arrow from the prediction to the real site; the warped grid of the method very faint behind (per province: one grid per province in its colour). Title: method and leave-one-out error. |
| `2b_the_grid` | Ptolemy's lat/lon grid warped by each method (one grid, or one clipped grid per province) with the jackknife ~95 % region (2.45 s.e., the 95 % region of a 2-D normal) of the corrected position at every second grid node, drawn at true scale: small almost everywhere, large where a province map rests on few places (northern Lusitania). |
| `3_how_good` | One bar per method: leave-one-out MAE, median (white tick) and 90th percentile (black tick), R² and the Holm-corrected p against the baseline (`*` = significant). |
| `4_confidence` | 90 % circle around the prediction of ten known cities and of every miss (green: real site inside, orange: outside), suspect places ringed; coverage of the 80 / 90 % circles against the promise; error of the places of each confidence level. Best method. |
| `5_residuals` | (a) vector Moran's I of the leave-one-out residuals per 50 km bin with the 95 % permutation band (baseline and best); (b) the best method's residual vectors at true scale; (c) average error after a shift only, after the map, after a local IDW correction of the residuals (neighbours around the predicted position) and the oracle (neighbours around the real site). |

## Two styles

`figures.styles` (`params.yaml`) lists the looks to draw; `src/figures/style.py` defines them and
every figure function asks the active style for its size and switches, so there is one plotting
code path per figure:

| | `slides` | `paper` |
|---|---|---|
| size | wide canvas, cropped | final size: one column (`figures.paper.single_mm`, 88 mm: data, how good) or full width (`double_mm`, 183 mm: problem, correction, grid, confidence); only the white margin is cropped |
| text | title, subtitle and caption inside the figure, descriptive panel titles, value labels | none inside the figure: bold panel labels (a), (b), (c), everything else in the paper caption; 7 pt sans-serif (Arial / Helvetica / Liberation Sans) |
| lines, markers | 0.6-1.1 pt | 0.25-0.75 pt, smaller markers |
| basemap | shaded relief, sea tint, rivers, north arrow | white sea, light grey land, thin coastline, light graticule with degree labels, plain 200 km bar |
| legends | framed, inside the maps | frameless, below the panels |
| `3_how_good` | annotated bars | dot plot: mean (filled) and median (open) per method, `*` = Holm-significant |
| files | PNG 300 dpi + PDF | PDF (TrueType fonts embedded, `pdf.fonttype` 42) + PNG 600 dpi |

`figures.skip.paper: [residuals]`: the residual analysis is not a paper figure (it stays in the
`residuals` stage and in `slides/`).

All maps are on an equal-area projection (EPSG:3035) and every map panel has a 200 km scale bar:
arrows, circles and ellipses are all drawn at true scale (no magnification).

Basemap: ETRS89-LAEA (EPSG:3035), hillshade from the Terrarium DEM, Natural Earth coastline;
province outlines are approximate (dissolved Voronoi cells of the places of each chapter).
`python3 -m src.site_prior download` fetches the geodata once.
