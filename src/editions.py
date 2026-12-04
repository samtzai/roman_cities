"""
Multi-edition support: Madrid, Graecus (Vaticanus) and Müller editions of Ptolemy.

* ``normalize_city_names``  - strip whitespace and unify known spelling variants
* ``align_editions``        - one table per edition, same cities in the same order
* ``fused_dataset``         - consensus dataset (mean of the Ptolemaic coordinates)
* ``disagreement_report``   - per-city spread between editions, flagging the edition that
  disagrees with the other two (a likely copying / transcription error)

The fused dataset is registered in ``config.DATASETS`` as ``fused_mean98`` with the
virtual path ``FUSED_MEAN98`` and is built on the fly by ``DataLoader.load_data``.

Usage::

    python -m src.editions                  # print the disagreement report
    python -m src.editions -o outs/editions_report.csv
"""

import argparse
from typing import Dict, Optional, Sequence

import numpy as np
import pandas as pd

from .config import DATASETS, FUSED_MEAN98, DataConfig

EDITIONS_98 = ("madrid98", "greacus98", "muller98")

# Spelling variants of the same city across editions -> canonical name
CITY_ALIASES: Dict[str, str] = {"ACCINIPO": "ACINIPPO"}


def normalize_city_names(df: pd.DataFrame, city_col: str = "City") -> pd.DataFrame:
    """Return a copy with stripped, alias-resolved city names."""
    df = df.copy()
    df[city_col] = df[city_col].astype(str).str.strip().replace(CITY_ALIASES)
    return df


def _read(path: str, cols: DataConfig) -> pd.DataFrame:
    return normalize_city_names(pd.read_excel(path), cols.city_col)


def align_editions(
    editions: Sequence[str] = EDITIONS_98,
    cols: Optional[DataConfig] = None,
    tables: Optional[Dict[str, pd.DataFrame]] = None,
) -> Dict[str, pd.DataFrame]:
    """
    Load the editions and align them on the city name (order of the first edition).

    The modern coordinates of the first edition are used for all of them (the editions only
    differ by rounding there), so every edition is evaluated against the same ground truth.

    Args:
        editions: dataset names (keys of ``config.DATASETS``).
        tables: optional pre-loaded ``{name: DataFrame}`` (used by the tests).

    Raises:
        ValueError: if the editions do not contain the same set of cities.
    """
    cols = cols or DataConfig()
    if tables is None:
        tables = {e: _read(DATASETS[e], cols) for e in editions}
    else:
        tables = {e: normalize_city_names(tables[e], cols.city_col) for e in editions}
    ref = tables[editions[0]]
    ref_cities = list(ref[cols.city_col])
    if len(set(ref_cities)) != len(ref_cities):
        raise ValueError(f"Duplicated city names in {editions[0]}")
    modern = [cols.modern_lat_col, cols.modern_lon_col]
    aligned = {}
    for e in editions:
        t = tables[e]
        diff = set(t[cols.city_col]) ^ set(ref_cities)
        if diff:
            raise ValueError(f"Cities differ between {editions[0]} and {e}: {sorted(diff)}")
        t = t.set_index(cols.city_col).loc[ref_cities].reset_index()
        t[modern] = ref[modern].values
        aligned[e] = t
    return aligned


def fused_dataset(
    editions: Sequence[str] = EDITIONS_98,
    how: str = "mean",
    cols: Optional[DataConfig] = None,
    tables: Optional[Dict[str, pd.DataFrame]] = None,
) -> pd.DataFrame:
    """Consensus dataset: per-city mean (or median) of the Ptolemaic coordinates."""
    cols = cols or DataConfig()
    aligned = align_editions(editions, cols, tables)
    ptol = [cols.ptolemy_lat_col, cols.ptolemy_lon_col]
    stack = np.stack([aligned[e][ptol].values for e in editions])
    agg = {"mean": np.mean, "median": np.median}[how]
    fused = aligned[editions[0]].copy()
    fused[ptol] = agg(stack, axis=0)
    return fused


def load_virtual(path: str, cols: Optional[DataConfig] = None) -> pd.DataFrame:
    """Build a virtual dataset from its registry path (``FUSED_MEAN98`` or an expanded view)."""
    if path == FUSED_MEAN98:
        return fused_dataset(EDITIONS_98, "mean", cols)
    if path.startswith("virtual:hispania_expanded"):
        from .places import load_expanded

        return load_expanded(path.split(":", 1)[1])
    raise ValueError(f"Unknown virtual dataset: {path}")


def disagreement_report(
    editions: Sequence[str] = EDITIONS_98,
    tol_deg: float = 0.34,
    cols: Optional[DataConfig] = None,
    tables: Optional[Dict[str, pd.DataFrame]] = None,
) -> pd.DataFrame:
    """
    Per-city spread of the Ptolemaic coordinates between editions.

    A city is flagged ``suspect_edition = X`` when, for some coordinate, edition X differs by
    more than ``tol_deg`` (default 0.34 deg, i.e. more than 20') from the median of the
    editions while the others agree with it: the typical signature of a copying error in X.
    Cities where the editions disagree with no clear majority are flagged ``"no majority"``.

    Returns:
        DataFrame sorted by the largest spread, one row per city with a disagreement.
    """
    cols = cols or DataConfig()
    aligned = align_editions(editions, cols, tables)
    rows = []
    for i, city in enumerate(aligned[editions[0]][cols.city_col]):
        row = {"City": city}
        suspects = set()
        no_majority = False
        for c in (cols.ptolemy_lat_col, cols.ptolemy_lon_col):
            vals = np.array([aligned[e][c].iloc[i] for e in editions], dtype=float)
            for e, v in zip(editions, vals):
                row[f"{c}_{e}"] = v
            row[f"spread_{c}"] = vals.max() - vals.min()
            off = np.abs(vals - np.median(vals)) > tol_deg
            if off.sum() == 1:
                suspects.add(editions[int(np.argmax(off))])
            elif off.sum() > 1:
                no_majority = True
        row["max_spread_deg"] = max(
            row[f"spread_{c}"] for c in (cols.ptolemy_lat_col, cols.ptolemy_lon_col)
        )
        row["suspect_edition"] = (
            "no majority" if no_majority else ", ".join(sorted(suspects)) if suspects else ""
        )
        rows.append(row)
    rep = pd.DataFrame(rows)
    rep = rep[rep.max_spread_deg > 0].sort_values("max_spread_deg", ascending=False)
    return rep.reset_index(drop=True)


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description="Disagreement report between Ptolemy editions")
    parser.add_argument("-e", "--editions", nargs="+", default=list(EDITIONS_98))
    parser.add_argument("--tol", type=float, default=0.34, help="degrees (default: >20')")
    parser.add_argument("-o", "--output", help="optional CSV output path")
    args = parser.parse_args(argv)
    rep = disagreement_report(args.editions, args.tol)
    flagged = rep[rep.suspect_edition != ""]
    print(f"{len(rep)} cities differ between editions; {len(flagged)} exceed {args.tol:.2f} deg")
    with pd.option_context("display.width", 200, "display.float_format", "{:.2f}".format):
        print(flagged.to_string(index=False))
    if args.output:
        rep.to_csv(args.output, index=False)
        print(f"Report written to {args.output}")


if __name__ == "__main__":
    main()
