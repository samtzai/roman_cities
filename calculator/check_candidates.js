/*
 * Runs the candidate finder, the literal inverse and the prompt of calc.js on both bundles and
 * prints the results as JSON (tests/test_candidates.py compares them with src/candidates.py):
 *
 *     node calculator/check_candidates.js
 *
 * Per mode: the predictions of every catalogue entry recomputed in JavaScript, the top 10 of the
 * finder at known sites, the inverse at every known site (rule) and of the forward affine position
 * (province / region given: must give back Ptolemy's coordinates), and the prompts of PROMPT_QUERIES.
 */
"use strict";
const fs = require("fs");
const path = require("path");
const { Calculator, EmpireCalculator, ptolemyText } = require("./calc.js");

const PROMPT_QUERIES = {
  hispania: [
    { ptolemy: [9.5, 39.9167], modern: [39.857, -4.024], name: "test place", methods: ["baseline", "best"] },
    { modern: [37.885, -4.779], n: 5, types: "all" },
    { ptolemy: [6.5, 38.0], prior: false },
  ],
  empire: [
    { ptolemy: [36.6667, 41.6667], modern: [41.902, 12.496], name: "Roma?" },
    { modern: [31.2, 29.9], n: 5 },
    { modern: [28.0, 80.0] },
    { ptolemy: [120.0, 20.0] },
  ],
};
const FRACTION_CASES = [0, 7.75, 40.4167, 36.9, 12.0833, -3.5, 10.9583, 5.1667, 22.5833, 41.25, 9.6667];

function load(mode) {
  const dir = mode === "empire" ? path.join(__dirname, "empire") : __dirname;
  const models = JSON.parse(fs.readFileSync(path.join(dir, "models.json"), "utf8"));
  const grid = new Uint8Array(fs.readFileSync(path.join(dir, models.raster.file)));
  const calc = mode === "empire" ? new EmpireCalculator(models, grid) : new Calculator(models, grid);
  calc.setCatalogue(JSON.parse(fs.readFileSync(path.join(dir, "candidates.json"), "utf8")));
  return calc;
}

function run(mode) {
  const calc = load(mode), cat = calc.catalogue, out = { pred: {}, finder: [], inverse: [], roundtrip: [], prompts: [] };
  const ids = Object.keys(calc.methods);
  for (const id of ids) {
    const m = calc.methods[id], q90 = m.uncertainty.q["0.9"], rec = { lat: [], lon: [], s: [] };
    cat.entries.forEach((e) => {
      const opts = { province: e.province, gap: e.gap, lowConf: false };
      if (mode === "empire") opts.region = e.region;
      else opts.isNew = !(e.known >= 0 && calc.places[e.known].original);
      const r = calc.predict(id, e.ptol_lat, e.ptol_lon, opts);
      rec.lat.push(r.lat); rec.lon.push(r.lon); rec.s.push(r.radius_90 / q90);
    });
    out.pred[id] = rec;
  }
  const step = mode === "empire" ? 7 : 1;
  calc.places.forEach((p, i) => {
    if (i % step) return;
    for (const id of ["baseline", "best"]) for (const types of ["sites", "all"]) {
      const rows = calc.findCandidates(p.lat, p.lon, id, 10, types);
      out.finder.push({ place: i, method: id, types, rows: rows.map((r) => [r.index, r.distance_km, Number.isNaN(r.level) ? null : r.level]) });
    }
    out.inverse.push(calc.inverse(p.lat, p.lon).map((r) => ({ method: r.method, region: r.region, province: r.province,
      modelled: r.modelled, ptol_lon: r.ptol_lon, ptol_lat: r.ptol_lat, pm_lon: r.pm_lon, pm_lat: r.pm_lat, semi_major: r.semi_major })));
  });
  calc.places.forEach((p) => {
    const rec = {};
    for (const id of ids) {
      const m = calc.methods[id];
      const [la, lo] = mode === "empire" ? calc.mapPoint(m, p.ptol_lat, p.ptol_lon, p.region, p.province) : calc.mapPoint(m, p.ptol_lat, p.ptol_lon, p.province);
      const r = calc.inverse(la, lo, [id], { province: p.province, region: p.region })[0];
      rec[id] = [r.ptol_lon, r.ptol_lat];
    }
    out.roundtrip.push(rec);
  });
  out.prompts = PROMPT_QUERIES[mode].map((q) => calc.llmPrompt(q));
  return out;
}

process.stdout.write(JSON.stringify({ hispania: run("hispania"), empire: run("empire"), queries: PROMPT_QUERIES,
  fractions: FRACTION_CASES.map((x) => [x, ptolemyText(x)]) }));
