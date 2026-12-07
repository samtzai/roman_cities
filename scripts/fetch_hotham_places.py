"""Rebuild ``data/hotham2026_places_hispania.csv``: Hotham (2026) analysis set, Hispania only.

Hotham, T. (2026) Ptolemy's world, measured, https://github.com/Tristan-Hotham/ptolemy
(``data/places.csv``, commit ``03f01b6c``, CC BY 4.0; doi:10.5281/zenodo.23882603). Keeps the
chapters 2.04-2.06 (Baetica, Lusitania, Tarraconensis) and the columns used by ``paper_compare``:
Ptolemy's Omega/Xi coordinates, Hotham's modern coordinates and his per-place great-circle errors
(km) as written (f0), after his whole-oikoumene fits F1 (longitude stretch), F2 (affine) and F3
(Helmert), after the stretch fit of his Iberian regional map (f4) and after the Helmert fit of
that map in local km (shape).

    python scripts/fetch_hotham_places.py
"""

from __future__ import annotations

import pandas as pd

URL = (
    "https://raw.githubusercontent.com/Tristan-Hotham/ptolemy/"
    "03f01b6c8e37dafa89f00d5ab6317f6d1a0a1c84/data/places.csv"
)
COLS = [
    "id", "locality", "modern", "ch", "map", "ftype", "method", "confidence", "lon_o", "lat_o",
    "lon_x", "lat_x", "lat", "lon", "f0_km", "f1_km", "f2_km", "f3_km", "f4_km", "shape_km",
    "xi_km", "dev_km",
]  # fmt: skip


def main() -> None:
    h = pd.read_csv(URL, dtype={"id": str, "ch": str})
    h = h[h.ch.isin(["2.04", "2.05", "2.06"])]
    h[COLS].to_csv("data/hotham2026_places_hispania.csv", index=False)
    print(f"{len(h)} places written")


if __name__ == "__main__":
    main()
