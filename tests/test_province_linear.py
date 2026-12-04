"""Per-province affine maps (src/province_linear.py)."""

import numpy as np
import pandas as pd

from src.province_linear import ProvinceLinear, province_of


def _data(n=90, seed=0):
    rng = np.random.default_rng(seed)
    prov = np.array(["Baetica", "Lusitania", "Tarraconensis"])[np.arange(n) % 3]
    plat, plon = rng.uniform(36, 45, n), rng.uniform(3, 20, n)
    maps = {
        "Baetica": np.array([[37.5, -5.0], [0.9, 0.1], [-0.1, 0.70]]),
        "Lusitania": np.array([[38.5, -7.0], [0.8, 0.2], [-0.2, 0.75]]),
        "Tarraconensis": np.array([[40.0, -3.0], [0.7, -0.1], [-0.15, 0.80]]),
    }
    xd = np.column_stack([np.ones(n), plat - 40, plon - 10])
    y = np.stack([xd[i] @ maps[p] for i, p in enumerate(prov)])
    return pd.DataFrame(
        {
            "City": [f"xd{i}" for i in range(n)],
            "Ptolemy_Lat": plat,
            "Ptolemy_Lon": plon,
            "Modern_Lat": y[:, 0],
            "Modern_Lon": y[:, 1],
            "province": prov,
        }
    ), maps


def test_recovers_province_maps():
    df, maps = _data()
    m = ProvinceLinear(alpha=0.0).fit(df)
    for p, coef in maps.items():
        np.testing.assert_allclose(m.coef_[p], coef, atol=1e-8)
    pred = m.predict(df)
    np.testing.assert_allclose(pred, df[["Modern_Lat", "Modern_Lon"]].to_numpy(), atol=1e-8)


def test_strong_pooling_gives_global_slopes():
    df, _ = _data()
    m = ProvinceLinear(alpha=1e9).fit(df)
    for coef in m.coef_.values():
        np.testing.assert_allclose(coef[1:], m.global_[1:], atol=1e-5)


def test_unknown_province_uses_global_map():
    df, _ = _data()
    m = ProvinceLinear().fit(df)
    new = df.iloc[:3].copy()
    new["province"] = None
    assert list(province_of(new)) == ["Unknown"] * 3
    xd = np.column_stack([np.ones(3), new.Ptolemy_Lat - 40, new.Ptolemy_Lon - 10])
    np.testing.assert_allclose(m.predict(new), xd @ m.global_)
