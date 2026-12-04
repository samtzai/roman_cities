import numpy as np
import pandas as pd
import pytest

from src.uncertainty import conformal_radii, persistent_outliers


def _preds(err_by_edition, n_rep=2, n_folds=4):
    rows = []
    for ed, errs in err_by_edition.items():
        for rep in range(1, n_rep + 1):
            for i, e in enumerate(errs):
                rows.append(
                    dict(
                        dataset=ed,
                        model="m",
                        post="none",
                        repeat=rep,
                        fold=i % n_folds + 1,
                        city=f"c{i}",
                        err_km=e,
                    )
                )
    return pd.DataFrame(rows)


def test_conformal_radii_have_nominal_coverage():
    errs = np.random.default_rng(0).exponential(50, 400)
    res = conformal_radii(_preds({"d": errs}))
    assert res.loc[0, "cov80"] == pytest.approx(0.8, abs=0.05)
    assert res.loc[0, "cov90"] == pytest.approx(0.9, abs=0.05)
    assert res.loc[0, "r90_km"] == pytest.approx(np.quantile(errs, 0.9), rel=0.15)


def test_persistent_outliers_categories():
    base = np.full(20, 30.0)
    a, b, c = base.copy(), base.copy(), base.copy()
    a[0] = b[0] = c[0] = 300.0  # wrong everywhere -> persistent
    a[1] = 250.0  # only in edition a -> copying error
    out = persistent_outliers(
        _preds({"a": a, "b": b, "c": c}), ["a", "b", "c"], "m", radius_km=100
    ).set_index("city")
    assert out.loc["c0", "category"] == "all editions"
    assert out.loc["c1", "category"] == "single edition: a"
    assert out.loc["c2", "category"] == ""
