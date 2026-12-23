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

  /**
   * Ptolemy sites of a mode for the forward-tab search: every catalogue entry of the area
   * (candidates.json), with the known place it is (models.json) and its modern name.
   *   mode    "h98" | "h241" | "empire"
   *   modern  modern_places.json of the kind
   * Returns [{entry, id, ancient, label, modern, plon, plat, known, inMode, identified, province, region, type}]
   *   known   index in models.json places (-1 if the entry is not a known place)
   *   inMode  known place of the active mode (h98: one of the 98 curated cities)
   *   label   the known place's name (with " [catalogue id]" for homonyms) or the catalogue name
   */
  function sitesOf(mode, modern, models, cands) {
    if (!models || !cands) return [];
    const e = cands.entries, P = models.places, M = (modern && modern.known) || [];
    const extra = new Map((modern && modern.extra) || []);
    return e.id.map((id, i) => {
      const k = e.known[i], kp = k >= 0 ? P[k] : null;
      let mod = k >= 0 ? M[k] || "" : extra.get(i) || "";
      if (!mod && e.ident[i] >= 0 && cands.idents) {
        const idn = String(cands.idents[e.ident[i]][0] || "");
        if (idn.includes(" / ")) mod = idn.split(" / ").pop().trim();
      }
      const prov = cands.provinces[e.prov[i]] || "";
      const region = kp && kp.region ? kp.region : (e.reg[i] >= 0 ? cands.regions[e.reg[i]] || null : null);
      return { entry: i, id, ancient: e.name[i], label: kp ? kp.name : e.name[i], modern: mod,
        plon: kp ? kp.ptol_lon : e.plon[i], plat: kp ? kp.ptol_lat : e.plat[i], known: k,
        inMode: k >= 0 && (mode !== "h98" || !!kp.original), identified: e.ident[i] >= 0,
        province: kp ? kp.province : prov, region: region, type: cands.types[e.type[i]] || "" };
    });
  }

  /** "Lucus Augusti — Lugo (2.06.24.03)" (modern name left out when missing or equal to the ancient one). */
  function siteLabel(s) {
    const a = (s.label || s.ancient).replace(/ \[[^\]]*\]$/, "");
    const m = s.modern && fold(s.modern) !== fold(a) && fold(s.modern) !== fold(s.ancient) ? ` — ${s.modern}` : "";
    return `${a}${m} (${s.id})`;
  }

  /** Status of a site in the active mode, for the suggestion list. */
  function siteStatus(s, mode) {
    if (s.inMode) return "known place";
    if (s.known >= 0) return mode === "h98" ? "known place of the 241 (not of the 98)" : "known place";
    return s.identified ? "identified, not a known place of the model" : "unidentified";
  }

  /**
   * Ptolemy-site suggestions for a query, best first: the ancient name starts with the query, then
   * the modern name or the catalogue id does, then a word of a name does, then a name contains it.
   * Known places of the mode come before the other entries when the match is equally good.
   * Case and accents are ignored. At most `limit` results.
   */
  function siteSearch(sites, query, limit) {
    const q = fold(query);
    if (!q) return [];
    const scored = [];
    sites.forEach((s, i) => {
      const a = fold(s.ancient), l = fold(s.label || ""), m = fold(s.modern), id = fold(s.id);
      let r = -1;
      if (a.startsWith(q) || (l && l.startsWith(q))) r = 0;
      else if ((m && m.startsWith(q)) || id.startsWith(q)) r = 1;
      else if (words(s.ancient).some((w) => w.startsWith(q)) || words(s.label || "").some((w) => w.startsWith(q)) ||
        (m && words(s.modern).some((w) => w.startsWith(q)))) r = 2;
      else if (a.includes(q) || (l && l.includes(q)) || (m && m.includes(q)) || id.includes(q)) r = 3;
      if (r >= 0) scored.push([r, s.inMode ? 0 : s.known >= 0 ? 1 : 2, a, i, s]);
    });
        // known places first (the list shows them under their own heading), then by match quality
    scored.sort((x, y) => (x[4].known >= 0 ? 0 : 1) - (y[4].known >= 0 ? 0 : 1) || x[0] - y[0] || x[1] - y[1] || x[2].localeCompare(y[2]) || x[3] - y[3]);
    return scored.slice(0, limit || 12).map((x) => x[4]);
  }

  /**
   * Whether a known place (index of models.json places) belongs to the training set of a method.
   * spec as in trainingSet. For the Empire paper method, the place's own region is used.
   */
  function placeInTraining(index, methodId, spec) {
    const ts = trainingSet(methodId, spec);
    return { inTraining: ts.indices.includes(index), n: ts.n, scope: ts.scope, region: ts.region };
  }

  return { IN_SAMPLE_KM, fold, haversineKm: km, placesOf, label, localSearch, trainingSet, nearestOf, inSample, sitesOf, siteLabel, siteStatus, siteSearch, placeInTraining };
});
