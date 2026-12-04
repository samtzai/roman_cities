"""
Expanded Hispania dataset: the 98 curated cities plus the other identified places of
Ptolemy's Geography 2.4-2.6 (see ``scripts/build_expanded_hispania.py`` and
``data/SOURCES_expanded.md``).

The file keeps every row with its metadata (``place_type``, ``confidence``, ``is_island``,
``duplicate_of``, both recensions...). The registered datasets are filtered views of it:

* ``hispania_expanded``          - originals + new mainland places, all confidence levels
* ``hispania_expanded_certain``  - originals + new mainland places with ``confidence == certain``
* ``hispania_expanded_xi``       - like ``hispania_expanded`` but every row (originals included)
  uses the Xi recension of Graßhoff & Defaux (Omega when Xi has no value)

Islands (Baliares, Pityusae) and new rows duplicating an original city are always excluded.
"""

from pathlib import Path

import pandas as pd

EXPANDED_HISPANIA = "data/roman_places_hispania_expanded.xlsx"
EXPANDED_VARIANTS = ("hispania_expanded", "hispania_expanded_certain", "hispania_expanded_xi")


def read_expanded(path: str = EXPANDED_HISPANIA) -> pd.DataFrame:
    """All rows of the expanded file (no filtering)."""
    if not Path(path).exists():
        raise FileNotFoundError(
            f"{path} not found (build it with `python scripts/build_expanded_hispania.py`)"
        )
    df = pd.read_excel(path)
    df["duplicate_of"] = df["duplicate_of"].fillna("")
    return df


def load_expanded(
    variant: str = "hispania_expanded", path: str = EXPANDED_HISPANIA
) -> pd.DataFrame:
    """Filtered view ``variant`` (one of ``config.EXPANDED_VARIANTS``) of the expanded file."""
    if variant not in EXPANDED_VARIANTS:
        raise ValueError(f"Unknown expanded variant {variant!r}; choose from {EXPANDED_VARIANTS}")
    df = read_expanded(path)
    df = df[~df.is_island.astype(bool) & (df.duplicate_of == "")]
    if variant == "hispania_expanded_certain":
        df = df[df.is_original98 | (df.confidence == "certain")]
    if variant == "hispania_expanded_xi":
        df = df.copy()
        has_xi = df.Ptolemy_Lon_Xi.notna() & df.Ptolemy_Lat_Xi.notna()
        df["Ptolemy_Lon"] = df.Ptolemy_Lon_Xi.where(has_xi, df.Ptolemy_Lon_Omega)
        df["Ptolemy_Lat"] = df.Ptolemy_Lat_Xi.where(has_xi, df.Ptolemy_Lat_Omega)
        df = df.dropna(subset=["Ptolemy_Lon", "Ptolemy_Lat"])
    return df.reset_index(drop=True)
