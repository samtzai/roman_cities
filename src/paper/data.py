"""
Stage ``paper_data``: the 98 curated cities of the paper (one fixed set, guarded by its size).

The paper uses only the cities of ``data_variants[paper.data]`` (``d0_98``: the 98 curated cities,
Ptolemy after Müller 1883, modern positions from the IGN). The stage fails if the set does not
have ``paper.expect_n`` places, so no other set can leak into the paper. The selection criterion
of every city (itinerary, epigraphy or toponymy) is a column left empty until it is supplied.

    python3 -m src.paper.data --data outputs/data/places.csv --output-dir outputs/paper/data
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from src.utils.io import write_json
from src.utils.params import load_params

COLUMNS = [
    "City",
    "catalogue_id",
    "province",
    "Ptolemy_Lon",
    "Ptolemy_Lat",
    "Modern_Lon",
    "Modern_Lat",
    "recension_gap_deg",
]


class PaperSetError(ValueError):
    """The paper set is not the expected one."""


def select_paper_places(places: pd.DataFrame, variant: dict, expect_n: int) -> pd.DataFrame:
    """The paper's places (``data_variants[paper.data]``), checked against ``expect_n``."""
    if variant.get("subset") != "original":
        raise PaperSetError(f"the paper uses the curated cities only, got {variant}")
    out = places[places.is_original98.astype(bool)].reset_index(drop=True)
    if len(out) != expect_n:
        raise PaperSetError(f"paper set has {len(out)} places, expected {expect_n}")
    out = out[COLUMNS].copy()
    out["selection_criterion"] = pd.NA  # itinerary / epigraphy / toponymy: to be supplied
    return out


def load_paper_places(path: str | Path, expect_n: int | None = None) -> pd.DataFrame:
    """Read ``places98.csv`` (and check its size when ``expect_n`` is given)."""
    df = pd.read_csv(path)
    if expect_n is not None and len(df) != expect_n:
        raise PaperSetError(f"{path} has {len(df)} places, expected {expect_n}")
    return df


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--data", default="outputs/data/places.csv")
    ap.add_argument("--output-dir", default="outputs/paper/data")
    args = ap.parse_args(argv)
    p = load_params()
    pp = p["paper"]
    df = select_paper_places(pd.read_csv(args.data), p["data_variants"][pp["data"]], pp["expect_n"])
    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    df.to_csv(out / "places98.csv", index=False)
    write_json(
        {"n": len(df), "by_province": df.province.value_counts().sort_index().to_dict()},
        out / "metrics.json",
    )
    print(f"paper set: {len(df)} places -> {out / 'places98.csv'}")


if __name__ == "__main__":
    main()
