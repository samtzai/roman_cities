"""Schema and sanity checks of the Hispania paper outputs (run by the ``paper_test`` stage)."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path("outputs/paper")
pytestmark = pytest.mark.skipif(
    not (ROOT / "tables/numbers.tex").exists(), reason="paper outputs not built"
)


def test_data_is_the_98():
    df = pd.read_csv(ROOT / "data/places98.csv")
    assert len(df) == 98 and df.City.is_unique
    assert set(df.province) == {"Baetica", "Lusitania", "Tarraconensis"}


def test_orders_table():
    t = pd.read_csv(ROOT / "poly_compare/table.csv")
    assert list(t.degree) == [1, 2, 3]
    assert (t.loo_mae_km.between(40, 120)).all()
    assert t.bic_joint.idxmin() == 0  # the order-1 map is the BIC choice


def test_coverage_outputs():
    c = pd.read_csv(ROOT / "ellipses/coverage.csv")
    one = c[(c.degree == 1) & (c.sigma == "global") & (c.role == "paper")].iloc[0]
    assert one.k == 1.0 and one.lo <= one.expected <= one.hi
    reg = pd.read_csv(ROOT / "regions/coverage.csv")
    r = reg[
        (reg.degree == 1)
        & (reg.split == "loo")
        & (reg.region == "conformal_local")
        & (reg.level.round(2) == 0.95)
    ].iloc[0]
    assert r.observed >= 0.92  # the paper's 95 % region (nested leave-one-out)
    z = json.loads((ROOT / "ellipse_maps/metrics.json").read_text())["degree_1"]
    assert 2.0 < z["q95_sigma"] < 3.5 and z["q90_sigma"] < z["q95_sigma"]
    t2 = (ROOT / "tables/Table_2_coverage.tex").read_text()
    assert "tab:coverage" in t2 and "95\\,\\% Gaussian ellipse" in t2


def test_one_sigma_and_95_coverage_are_calibrated():
    """The 1σ ellipse covers about 39 % of the held-out cities, the 95 % region at least ~95 %."""
    c = pd.read_csv(ROOT / "ellipses/coverage.csv")
    for sig in ("global", "local"):
        r = c[(c.degree == 1) & (c.sigma == sig) & (c.role == "paper")].iloc[0]
        assert r.lo <= 0.3935 <= r.hi, (sig, r.observed)
    reg = pd.read_csv(ROOT / "regions/coverage.csv")
    r95 = reg[(reg.degree == 1) & (reg.region == "conformal_local") & (reg.level.round(2) == 0.95)]
    assert (r95.observed >= 0.92).all()


def test_extension_to_241():
    m = json.loads((ROOT / "extension/metrics.json").read_text())
    h98, h241 = m["h98"], m["h241"]
    assert h98["n"] == 98 and h241["n"] == 241
    for h in (h98, h241):
        assert 50 < h["loo_mae_km"] < 100 and h["block_mae_km"] >= h["loo_mae_km"] - 5
        assert 0.25 < h["cov_1sigma"] < 0.6 and h["cov_95"] >= 0.92
        # kriging with the weights at the true site is the optimistic test of the paper
        assert h["kriging_site_mae_km"] < h["kriging_pred_mae_km"]
    assert (ROOT / "extension/Table_4_extension.tex").exists()
    assert "\\numExtLoo" in (ROOT / "extension/numbers_ext.tex").read_text()


def test_identification_example():
    c = pd.read_csv(ROOT / "identification/candidates.csv")
    assert set(c.candidate) == {"Titulcia", "Móstoles", "Carranque", "Aranjuez"}
    assert ((c.P - np.exp(-0.5 * c.d_sigma**2)).abs() < 1e-9).all()  # Romera et al. 2025's P_out
    assert (c.in_1sigma == (c.d_sigma <= 1)).all() and c.in_95.all()
    assert c.coord_source.str.contains("Pleiades|Wikidata").all()  # every point has a source
    # the example is out of sample: Titulcia is not one of the 98 control cities
    places = pd.read_csv(ROOT / "data/places98.csv")
    assert "2.06.57.09" not in set(places.catalogue_id.astype(str))
    assert not places.City.str.upper().str.contains("TITULCIA").any()
    m = json.loads((ROOT / "identification/metrics.json").read_text())
    assert m["alt_reading"]["ptol_lon"] == 13.0  # Xi/Omega reading as a sensitivity check
    assert (ROOT / "identification/Figure_5_identification.pdf").exists()


def test_zones_and_figures():
    m = json.loads((ROOT / "ellipse_maps/metrics.json").read_text())
    assert m["degree_1"]["n_zones"] > 10
    figs = sorted(p.stem for p in (ROOT / "figures").glob("Figure_[0-9]*.pdf"))
    assert len(figs) <= 10 and figs[0].startswith("Figure_1")
