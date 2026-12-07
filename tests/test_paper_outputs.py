"""Schema and sanity checks of the Hispania paper outputs (run by the ``paper_test`` stage)."""

from __future__ import annotations

import json
from pathlib import Path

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
        & (reg.level.round(2) == 0.9)
    ].iloc[0]
    assert r.observed >= 0.85


def test_zones_and_figures():
    m = json.loads((ROOT / "ellipse_maps/metrics.json").read_text())
    assert m["degree_1"]["n_zones"] > 10
    figs = sorted(p.stem for p in (ROOT / "figures").glob("Figure_[0-9]*.pdf"))
    assert len(figs) <= 10 and figs[0].startswith("Figure_1")


def test_compare_knowledge_outliers():
    t = pd.read_csv(ROOT / "compare/table.csv").set_index("method")
    assert t.loc["affine", "spatial_mae_km"] == t.spatial_mae_km.min()
    assert abs(t.loc["affine", "loo_mae_km"] - pd.read_csv(ROOT / "poly_compare/table.csv")
               .set_index("degree").loc[1, "loo_mae_km"]) < 1e-9  # fmt: skip
    k = json.loads((ROOT / "knowledge/metrics.json").read_text())
    assert k["zones"]["n"] == json.loads((ROOT / "ellipse_maps/metrics.json").read_text())[
        "degree_1"]["n_zones"]  # fmt: skip
    o = json.loads((ROOT / "outliers/metrics.json").read_text())
    assert o["outside_90"] == json.loads((ROOT / "ellipse_maps/metrics.json").read_text())[
        "degree_1"]["outside_90"]  # fmt: skip


def test_display_items_within_jch_limit():
    body = sorted(p.stem for p in (ROOT / "figures").glob("Figure_[0-9]*.pdf"))
    tables = sorted(p.stem for p in (ROOT / "tables").glob("Table_[0-9]*.tex"))
    assert len(body) + 1 + len(tables) <= 10  # + the calculator screenshot (manuscript repo)


def test_kriging_at_true_site_and_at_predicted_position():
    loo = json.loads((ROOT / "spatial/metrics.json").read_text())["loo"]
    t = pd.read_csv(ROOT / "compare/table.csv").set_index("method")
    # the same LOO numbers from paper_spatial and paper_compare, at both kriging locations
    assert abs(t.loc["affine_kriging", "loo_mae_km"] - loo["gls_mae_km"]) < 1e-6
    assert abs(t.loc["affine_kriging_pred", "loo_mae_km"] - loo["gls_pred_mae_km"]) < 1e-6
    # the oracle (true site) is the optimistic one
    assert loo["gls_mae_km"] < loo["gls_pred_mae_km"]
