"""
Stage ``suspects``: places whose modern site disagrees strongly with Ptolemy's coordinates.

A data-quality list for human review (possible copying errors in the manuscripts or wrong
identifications). It uses the whole dataset, so it is **never** used to compute any metric:
the experiments clean only inside each training fold (``src/cleaning.py``).

For each place: mean out-of-fold error (km) of the global linear map over ``repeats``
shuffled K-folds, its robust z-score and the flag ``z > tau``; ``cleanlab_flag`` adds the
cleanlab opinion when the optional dependency is installed.

    python3 -m src.suspects --data outputs/data/places.csv \\
        --output outputs/reports/suspect_places.csv
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from src.cleaning import CleanlabCleaner, oof_errors, robust_z
from src.model import build_model
from src.utils.params import load_params

COLUMNS = ["City", "province", "is_original98", "confidence", "place_type", "recension_gap_deg"]


def find_suspects(
    places: pd.DataFrame, model_spec: dict, tau: float, folds: int, repeats: int, seed: int
) -> pd.DataFrame:
    err = np.mean(
        [
            oof_errors(places, lambda: build_model(model_spec), folds, seed + r)
            for r in range(repeats)
        ],
        axis=0,
    )
    out = places[COLUMNS].copy()
    out["oof_km"] = err
    out["z"] = robust_z(err)
    out["suspect"] = out.z > tau
    try:
        res = CleanlabCleaner(folds, max_remove_frac=1.0, seed=seed).fit_apply(places, err)
        out["cleanlab_flag"] = res.flagged
    except ImportError:
        out["cleanlab_flag"] = np.nan
    return out.sort_values("z", ascending=False).reset_index(drop=True)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--data", default="outputs/data/places.csv")
    parser.add_argument("--output", default="outputs/reports/suspect_places.csv")
    args = parser.parse_args(argv)
    params = load_params()
    sp = params["suspects"]
    places = pd.read_csv(args.data)
    out = find_suspects(
        places,
        params["models"][sp["model"]],
        sp["tau"],
        sp["inner_folds"],
        sp["repeats"],
        params["random_seed"],
    )
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(args.output, index=False)
    s = out[out.suspect]
    print(f"{len(s)} suspect places (z > {sp['tau']}): " + ", ".join(s.City))


if __name__ == "__main__":
    main()
