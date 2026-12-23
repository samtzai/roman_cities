/*
 * Checks the modern-place search and the in-sample detection of search.js on the exported data and
 * prints the results as JSON (tests/test_place_search.py checks them):
 *
 *     node calculator/check_search.js
 */
"use strict";
const fs = require("fs");
const path = require("path");
const S = require("./search.js");

const read = (f) => JSON.parse(fs.readFileSync(path.join(__dirname, f), "utf8"));
const modern = { hispania: read("modern_places.json"), empire: read("empire/modern_places.json") };
const hisp = { models: read("models.json"), paper: read("paper_models.json"), cands: read("candidates.json") };
const emp = { models: read("empire/models.json"), paper: read("empire/paper_models.json"), cands: read("empire/candidates.json") };

const listOf = (kind) => {
  const d = kind === "empire" ? emp : hisp;
  return S.placesOf(kind === "empire" ? modern.empire : modern.hispania, d.models, d.cands);
};
const labels = (mode, q, n) => S.localSearch(listOf(mode === "empire" ? "empire" : "hispania"), q, n || 8).map(S.label);

function place(kind, name) {
  const rows = listOf(kind);
  const r = rows.find((x) => x.ancient === name || x.modern === name);
  if (!r) throw new Error("no place " + name);
  return { lat: r.lat, lon: r.lon, known: r.known };
}

function status(mode, name, ids, offsetKm) {
  const kind = mode === "empire" ? "empire" : "hispania";
  const data = kind === "empire" ? emp : hisp;
  const p = place(kind, name);
  const lat = p.lat + (offsetKm || 0) / 111.2, lon = p.lon;
  // region of the point: the region of the nearest known place (enough for these checks)
  let region = null;
  if (kind === "empire") region = data.models.places[p.known].region;
  const spec = { mode, models: data.models, paper: data.paper, region };
  const res = S.inSample(lat, lon, ids.map((id) => ({ id, label: id })), spec);
  const out = { hit: res.hit ? res.hit.name : null };
  res.methods.forEach((m) => (out[m.id] = { inSample: m.inSample, n: m.n, region: m.region || null }));
  return out;
}

const out = {
  fold: [S.fold("Mérida"), S.fold("  ALMUÑÉCAR "), S.fold("Lugo")],
  counts: { hispania: listOf("hispania").length, empire: listOf("empire").length },
  search: {
    lugo_h98: labels("h98", "lugo"),
    LUGO_h241: labels("h241", "LUGO"),
    merida: labels("h98", "merida"),
    Merida_accent: labels("h98", "Mérida"),
    lucus: labels("h98", "lucus"),
    emerita: labels("h98", "emerita"),
    empty: labels("h98", ""),
    lugo_empire: labels("empire", "lugo"),
    ourense: labels("h98", "ourense"),
  },
  training: {},
  insample: {
    h98_lugo: status("h98", "Lucus Augusti", ["paper1", "paper2", "baseline", "reference", "best"]),
    h98_suel: status("h98", "Suel", ["paper1", "baseline", "reference", "best"]),
    h241_suel: status("h241", "Suel", ["paper1", "baseline", "reference", "best"]),
    empire_lugo: status("empire", "Lucus Augusti", ["paper1", "baseline", "reference", "best"]),
    h98_lugo_3km: status("h98", "Lucus Augusti", ["paper1"], 3),
    h98_lugo_8km: status("h98", "Lucus Augusti", ["paper1", "reference"], 8),
  },
};
["h98", "h241"].forEach((mode) => {
  ["paper1", "baseline", "reference", "best"].forEach((id) => {
    const t = S.trainingSet(id, { mode, models: hisp.models, paper: hisp.paper });
    out.training[`${mode}_${id}`] = t.n;
  });
});
["paper1", "baseline", "best"].forEach((id) => {
  const t = S.trainingSet(id, { mode: "empire", models: emp.models, paper: emp.paper, region: "EU03" });
  out.training[`empire_${id}_EU03`] = t.n;
});
process.stdout.write(JSON.stringify(out, null, 1));
