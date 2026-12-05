"""
Stage ``empire_prepare``: the table of places the empire-wide experiments use.

From ``data/ptolemy_oikoumene_places.csv`` (every identified place of the Geography) keep the
places of provinces that belonged to the Roman Empire around AD 150 (``empire.viability.
empire_status``) and of regions with at least ``min_region_places`` such places. Outputs:

* ``places.csv``   - the modelled places (region, province, place type, confidence...);
* ``regions.csv``  - one row per modelled region: projection centre, bounding box, counts;
* ``excluded.csv`` - every province left out and why (documented, not silently dropped).

    python3 -m src.empire.prepare --output-dir outputs/empire/data
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from src.empire.projection import region_centres
from src.utils.params import load_params

REQUIRED = [
    "City",
    "catalogue_id",
    "Ptolemy_Lat",
    "Ptolemy_Lon",
    "Modern_Lat",
    "Modern_Lon",
    "province",
    "region_id",
    "region",
    "empire_status",
    "place_type",
    "confidence",
    "recension_gap_deg",
    "site_id",
]


def select_places(raw: pd.DataFrame, viability: dict) -> tuple[pd.DataFrame, pd.DataFrame]:
    """``(places, excluded)``: modelled places and the provinces left out with the reason."""
    missing = set(REQUIRED) - set(raw.columns)
    if missing:
        raise ValueError(f"dataset lacks columns {sorted(missing)}")
    in_empire = raw.empire_status.isin(viability["empire_status"])
    n_region = raw[in_empire].groupby("region_id").size()
    ok_region = n_region[n_region >= viability["min_region_places"]].index
    keep = in_empire & raw.region_id.isin(ok_region)
    reason = pd.Series("", index=raw.index)
    reason[~in_empire] = "outside the Roman Empire c. AD 150"
    reason[in_empire & ~keep] = (
        f"region has fewer than {viability['min_region_places']} identified places"
    )
    ex = (
        raw[~keep]
        .assign(reason=reason[~keep])
        .groupby(["region_id", "region", "province", "empire_status", "reason"])
        .size()
        .rename("n_identified")
        .reset_index()
    )
    return raw[keep].reset_index(drop=True), ex


def region_table(places: pd.DataFrame) -> pd.DataFrame:
    """Per-region projection centre, bounding box (rounded outwards) and counts."""
    centres = region_centres(places)
    rows = []
    for r, g in places.groupby("region_id"):
        lat0, lon0 = centres[r]
        rows.append(
            {
                "region_id": r,
                "region": g.region.iloc[0],
                "lat0": lat0,
                "lon0": lon0,
                "lon_min": float(g.Modern_Lon.min() // 1 - 1),
                "lat_min": float(g.Modern_Lat.min() // 1 - 1),
                "lon_max": float(-(-g.Modern_Lon.max() // 1) + 1),
                "lat_max": float(-(-g.Modern_Lat.max() // 1) + 1),
                "n_places": len(g),
                "n_provinces": g.province.nunique(),
                "n_sites": g.site_id.nunique(),
                "pct_confident": float(100 * g.confidence.isin(["certain", "probable"]).mean()),
            }
        )
    return pd.DataFrame(rows)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--output-dir", default="outputs/empire/data")
    args = parser.parse_args(argv)
    params = load_params()["empire"]
    raw = pd.read_csv(params["dataset"])
    places, excluded = select_places(raw, params["viability"])
    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    places.to_csv(out / "places.csv", index=False)
    region_table(places).to_csv(out / "regions.csv", index=False)
    excluded.to_csv(out / "excluded.csv", index=False)
    print(
        f"{len(places)} places in {places.region_id.nunique()} regions, "
        f"{places.province.nunique()} provinces ({len(raw) - len(places)} places excluded)"
    )


if __name__ == "__main__":
    main()
