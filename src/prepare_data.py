"""
Stage ``prepare_data``: build the table of places used by every experiment.

One row per usable place of Ptolemy's Geography II.4-6 (the 98 curated cities plus the other
identified mainland places, see ``src/places.py``). Besides the Müller/Xi coordinates used by
default it keeps the all-Xi coordinates (``Ptolemy_Lat_Xi`` / ``Ptolemy_Lon_Xi``) for the edition
ablation and the metadata used by the per-city uncertainty model.

    python3 -m src.prepare_data --output-dir outputs/data
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from src.places import load_expanded
from src.utils.params import load_params

COLUMNS = [
    "City",
    "catalogue_id",
    "Ptolemy_Lat",
    "Ptolemy_Lon",
    "Ptolemy_Lat_Xi",
    "Ptolemy_Lon_Xi",
    "Modern_Lat",
    "Modern_Lon",
    "province",
    "is_original98",
    "confidence",
    "place_type",
    "recension_gap_deg",
    "source_group",
]


def build_places(path: str, variant: str = "hispania_expanded") -> pd.DataFrame:
    """Places table (see module docstring); rows keep the order of the source file."""
    df = load_expanded(variant, path)
    xi = load_expanded("hispania_expanded_xi", path).set_index("catalogue_id")
    df = df.copy()
    df["Ptolemy_Lat_Xi"] = df.catalogue_id.map(xi.Ptolemy_Lat).fillna(df.Ptolemy_Lat)
    df["Ptolemy_Lon_Xi"] = df.catalogue_id.map(xi.Ptolemy_Lon).fillna(df.Ptolemy_Lon)
    # homonyms (e.g. Mirobriga in three provinces) get their catalogue number appended
    dup = df.City.duplicated(keep=False)
    df.loc[dup, "City"] = df.City[dup] + " [" + df.catalogue_id[dup].astype(str) + "]"
    df["is_original98"] = df.is_original98.astype(bool)
    df["recension_gap_deg"] = df.recension_gap_deg.fillna(0.0).astype(float)
    df["source_group"] = df.confidence.where(~df.is_original98, "original")
    if df.City.duplicated().any():
        raise ValueError(f"duplicated city names: {df.City[df.City.duplicated()].tolist()}")
    return df[COLUMNS].reset_index(drop=True)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--output-dir", default="outputs/data")
    args = parser.parse_args(argv)
    params = load_params()["dataset"]
    places = build_places(params["path"], params["variant"])
    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    places.to_csv(out / "places.csv", index=False)
    n_orig = int(places.is_original98.sum())
    print(f"{len(places)} places ({n_orig} original, {len(places) - n_orig} new) -> {out}")


if __name__ == "__main__":
    main()
