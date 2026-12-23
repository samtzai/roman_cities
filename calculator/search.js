/*
 * Modern-place search and in-sample check of the calculator, with no DOM and no dependencies.
 * It runs in the browser (global `PtolemySearch`) and in Node (`require`); tests/test_place_search.py
 * checks it with Node.
 *
 * * Local suggestions: the modern places of the data (modern_places.json, built by
 *   scripts/build_modern_places.py), matched without regard to case or accents.
 * * In-sample check: whether a modern position is (within a few km of) a known place used to fit
 *   each method, decided per method, because the methods are not all fitted on the same places.
 */
(function (root, factory) {
  if (typeof module === "object" && module.exports) module.exports = factory();
  else root.PtolemySearch = factory();
})(typeof self !== "undefined" ? self : this, function () {
  "use strict";

  const IN_SAMPLE_KM = 5;

  /** Lower case, without accents ("Mérida" -> "merida"). */
  function fold(s) {
    return String(s === null || s === undefined ? "" : s).normalize("NFD").replace(/[\u0300-\u036f]/g, "").toLowerCase().trim();
  }

  const km = (a, b, c, d) => {
    const R = 6371.0088, r = Math.PI / 180;
    const dl = (c - a) * r, dn = (d - b) * r;
    const h = Math.sin(dl / 2) ** 2 + Math.cos(a * r) * Math.cos(c * r) * Math.sin(dn / 2) ** 2;
    return 2 * R * Math.asin(Math.min(1, Math.sqrt(h)));
  };

  /**
   * Modern places of a mode, joining modern_places.json (modern names) with the data the page loads:
   *   modern  modern_places.json of the kind ({known: [name per known place], extra: [[entry, name]]})
   *   models  models.json of the kind (places with name, lat, lon)
   *   cands   candidates.json of the kind (entries.id / name / known / ident, idents)
   * Returns [{modern, ancient, lat, lon, known}] (known = index in models.json places, -1 if none).
   */
  function placesOf(modern, models, cands) {
    if (!modern || !models || !cands) return [];
    const e = cands.entries, names = {}, ids = {};
    e.known.forEach((k, i) => { if (k >= 0) { names[k] = e.name[i]; ids[k] = e.id[i]; } });
    const out = models.places.map((p, k) => ({ modern: modern.known[k] || "", ancient: names[k] || p.name,
      lat: p.lat, lon: p.lon, known: k, id: ids[k] || null }));
    (modern.extra || []).forEach(([i, m]) => {
      const j = e.ident[i];
      if (j < 0) return;
      const idn = cands.idents[j];
      out.push({ modern: m || "", ancient: e.name[i], lat: idn[1], lon: idn[2], known: -1, id: e.id[i] });
    });
    return out;
  }

  /** Label of a suggestion: "Lugo — Lucus Augusti" (only one name when they are the same). */
  function label(p) {
    if (!p.modern) return p.ancient;
    return fold(p.modern) === fold(p.ancient) ? p.modern : `${p.modern} — ${p.ancient}`;
  }

  const words = (s) => fold(s).split(/[^\p{L}\p{N}]+/u).filter(Boolean);

  /**
   * Local suggestions for a query, best first: the modern name starts with the query, then the
   * ancient name does, then a word of either starts with it, then either contains it.
   * Case and accents are ignored. At most `limit` results.
   */
  function localSearch(places, query, limit) {
    const q = fold(query);
    if (!q) return [];
    const scored = [];
    places.forEach((p, i) => {
      const m = fold(p.modern), a = fold(p.ancient);
      let s = -1;
      if (m && m.startsWith(q)) s = 0;
      else if (a.startsWith(q)) s = 1;
      else if (words(p.modern).some((w) => w.startsWith(q)) || words(p.ancient).some((w) => w.startsWith(q))) s = 2;
      else if ((m && m.includes(q)) || a.includes(q)) s = 3;
      if (s >= 0) scored.push([s, p.known >= 0 ? 0 : 1, m || a, i, p]);
    });
    scored.sort((x, y) => x[0] - y[0] || x[1] - y[1] || x[2].localeCompare(y[2]) || x[3] - y[3]);
    const seen = new Set(), out = [];
    for (const it of scored) {
      const key = label(it[4]) + "|" + it[4].lat.toFixed(3) + "|" + it[4].lon.toFixed(3);
      if (seen.has(key)) continue;
      seen.add(key);
      out.push(it[4]);
      if (out.length >= (limit || 8)) break;
    }
    return out;
  }

  /**
   * Known places (indices of models.json places) used to fit one method.
   * spec: {mode, models, paper, region}
   *   mode   "h98" | "h241" | "empire"
   *   models models.json of the kind (methods with trained_on, places with `original`)
   *   paper  paper_models.json of the kind (areas with place_index)
   *   region Empire: region of the modern position (the paper method is fitted per region)
   * Returns {indices: [...], n, scope} where scope describes the training set.
   */
  function trainingSet(methodId, spec) {
    const places = spec.models.places;
    const all = places.map((_, i) => i);
    const isPaper = /^paper[123]$/.test(methodId);
    if (isPaper) {
      if (spec.mode === "empire") {
        const area = spec.region && spec.paper.areas[spec.region];
        if (!area) return { indices: [], n: 0, scope: "region not modelled" };
        return { indices: area.place_index.slice(), n: area.place_index.length, scope: "region", region: spec.region };
      }
      const area = spec.paper.areas[spec.mode === "h241" ? "h241" : "h98"];
      return { indices: area.place_index.slice(), n: area.place_index.length, scope: "hispania" };
    }
    const m = spec.models.methods.find((x) => x.id === methodId);
    if (!m) return { indices: [], n: 0, scope: "unknown method" };
    if (spec.mode !== "empire" && m.trained_on === 98) {
      // d0_98: the linear map fitted on the 98 curated cities only
      const idx = all.filter((i) => places[i].original);
      return { indices: idx, n: idx.length, scope: "hispania" };
    }
    // d1_241, and every Empire model: the global map is fitted on all known places, and the
    // regional / provincial maps of the pooled models are shrunk towards it, so every known
    // place takes part in the fit
    return { indices: all, n: all.length, scope: spec.mode === "empire" ? "empire" : "hispania" };
  }

  /**
   * Nearest known place of a set to a modern position: {index, km} or null.
   */
  function nearestOf(indices, places, lat, lon) {
    let best = null;
    indices.forEach((i) => {
      const d = km(lat, lon, places[i].lat, places[i].lon);
      if (!best || d < best.km) best = { index: i, km: d };
    });
    return best;
  }

  /**
   * In-sample status of a modern position for each method.
   * methods: [{id, label}] in display order.
   * Returns {hit: {index, km, lat, lon} | null, methods: [{id, label, inSample, n, scope, region, nearestKm}]}
   * hit is the nearest known place (of any method's training set) within `maxKm` (default 5 km).
   */
  function inSample(lat, lon, methods, spec, maxKm) {
    const lim = maxKm === undefined ? IN_SAMPLE_KM : maxKm;
    const places = spec.models.places;
    const rows = methods.map((m) => {
      const ts = trainingSet(m.id, spec);
      const near = nearestOf(ts.indices, places, lat, lon);
      return { id: m.id, label: m.label, n: ts.n, scope: ts.scope, region: ts.region, indices: ts.indices,
        nearest: near, inSample: !!near && near.km <= lim };
    });
    // the nearest known place of the data within maxKm: it may belong to a method's training set or not
    const near = nearestOf(places.map((_, i) => i), places, lat, lon);
    let hit = near && near.km <= lim ? { index: near.index, km: near.km } : null;
    if (hit) { hit.lat = places[hit.index].lat; hit.lon = places[hit.index].lon; hit.name = places[hit.index].name; }
    return { hit, methods: rows, any: rows.some((r) => r.inSample), maxKm: lim };
  }

  return { IN_SAMPLE_KM, fold, haversineKm: km, placesOf, label, localSearch, trainingSet, nearestOf, inSample };
});
