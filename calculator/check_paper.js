/*
 * Runs the paper method of calc.js (PaperModel, PaperTools) on the three data modes and prints the
 * results as JSON; tests/test_paper_calculator.py compares them with src/paper_calculator.py and
 * with the numbers of the paper:
 *
 *     node calculator/check_paper.js
 *
 * Per area: the recomputed validation (coefficients, 1-sigma axes, leave-one-out error, 1-sigma
 * coverage, conformal radii q68 / q95 and, for the 98, the nested 68 % and 95 % coverages), the forward prediction of
 * every known place (orders 1-3 and kriging), the finder at a few known sites and the inverse.
 * Prompts: the context and the text of PROMPT_QUERIES (Python's build_prompt must give the same text).
 */
"use strict";
const fs = require("fs");
const path = require("path");
const { Calculator, EmpireCalculator } = require("./calc.js");

const MODES = { h98: ["hispania", "h98"], h241: ["hispania", "h241"], empire: ["empire", null] };
const PROMPT_QUERIES = {
  h98: [
    { ptolemy: [9.5, 39.9167], modern: [39.857, -4.024], name: "test place", methods: ["paper1", "paper2", "paper3"] },
    { modern: [37.885, -4.779], n: 5, types: "all" },
    { ptolemy: [6.5, 38.0], kriging: true },
  ],
  h241: [{ ptolemy: [9.5, 39.9167], modern: [39.857, -4.024] }],
  empire: [
    { ptolemy: [36.6667, 41.6667], modern: [41.902, 12.496], name: "Roma?" },
    { modern: [31.2, 29.9], n: 5, kriging: true },
    { modern: [28.0, 80.0] },
    { ptolemy: [120.0, 20.0] },
  ],
};

function load(kind, area) {
  const dir = kind === "empire" ? path.join(__dirname, "empire") : __dirname;
  const read = (f) => JSON.parse(fs.readFileSync(path.join(dir, f), "utf8"));
  const models = read("models.json");
  const grid = new Uint8Array(fs.readFileSync(path.join(dir, models.raster.file)));
  const calc = kind === "empire" ? new EmpireCalculator(models, grid) : new Calculator(models, grid);
  calc.setCatalogue(read("candidates.json"));
  calc.attachPaper(read("paper_models.json"), area);
  return calc;
}

function csv(file) {
  const [head, ...rows] = fs.readFileSync(file, "utf8").trim().split(/\r?\n/);
  const keys = head.split(",");
  return rows.map((r) => Object.fromEntries(r.split(",").map((v, i) => [keys[i], v])));
}

function run(key) {
  const [kind, area] = MODES[key], calc = load(kind, area), out = { areas: {}, prompts: [], contexts: [] };
  Object.entries(calc.paperAreas).forEach(([k, pm]) => {
    const rec = { validate: {}, pred: {}, finder: [], inverse: [] };
    [1, 2, 3].forEach((d) => {
      if (!pm.models[d]) return;
      rec.validate[d] = pm.validate(d, key === "h98" && d === 1);
      rec.pred[d] = pm.places.map((p) => { const r = pm.predict(d, p.ptol_lat, p.ptol_lon, false); return [r.lat, r.lon, ...r.sigma]; });
    });
    if (pm.kr) rec.pred.kriging = pm.places.map((p) => { const r = pm.predict(1, p.ptol_lat, p.ptol_lon, true); return [r.lat, r.lon, ...r.sigma]; });
    const step = Math.max(1, Math.floor(pm.places.length / 6));
    for (let i = 0; i < pm.places.length; i += step) {
      const p = pm.places[i];
      [1, 3].forEach((d) => {
        if (!pm.models[d]) return;
        const r = pm.inverse(d, p.lat, p.lon), f = pm.mapPoint(d, r.ptol_lat, r.ptol_lon, false);
        rec.inverse.push({ place: i, degree: d, ptol_lon: r.ptol_lon, ptol_lat: r.ptol_lat, pm_lon: r.pm_lon, pm_lat: r.pm_lat, back: f, converged: r.converged });
      });
    }
    out.areas[k] = rec;
  });
  // reference predictions of the paper (stage paper_ellipse_maps): zone nodes and the 98 cities
  const zfile = path.join(__dirname, "..", "outputs", "paper", "ellipse_maps", "zones.csv");
  if (key === "h98" && fs.existsSync(zfile)) {
    const pm = calc.paperModel();
    out.zones = csv(zfile).map((z) => { const r = pm.predict(+z.degree, +z.ptol_lat, +z.ptol_lon, false);
      return [+z.degree, r.lat, r.lon, ...r.sigma, r.a_km, r.b_km, r.azimuth_deg, r.q95, r.q68]; });
    out.cities = [];
    pm.places.forEach((p, i) => [1, 2, 3].forEach((d) => {
      const r = pm.predict(d, p.ptol_lat, p.ptol_lon, false), s = pm.score(r, p.lat, p.lon, d);
      out.cities.push([i, d, r.lat, r.lon, s.d, s.inside_95, s.inside_68]);
    }));
  }
  // the identification examples of the paper (stage paper_identification): prediction, zone sigma,
  // q68 / q95 and the score of every candidate, from the same CSV the pipeline reads
  const ifile = path.join(__dirname, "..", "data", "identification_candidates.csv");
  if (key === "h98" && fs.existsSync(ifile)) {
    const pm = calc.paperModel();
    const lines = fs.readFileSync(ifile, "utf8").split(/\r?\n/).filter((l) => l && !l.startsWith("#"));
    const keys = lines[0].split(",");
    const split = (l) => l.match(/("([^"]*)"|[^,]*)(,|$)/g).map((v) => v.replace(/,$/, "").replace(/^"|"$/g, ""));
    out.identification = lines.slice(1).map((l) => {
      const row = Object.fromEntries(split(l).map((v, i) => [keys[i], v]));
      const r = pm.predict(1, +row.ptol_lat, +row.ptol_lon, false), sc = pm.score(r, +row.lat, +row.lon, 1);
      return { city: row.city, candidate: row.candidate, pred_lat: r.lat, pred_lon: r.lon, a_km: r.a_km,
        b_km: r.b_km, q68: r.q68, q95: r.q95, d_sigma: sc.d, P: sc.P, in_68: sc.inside_68, in_95: sc.inside_95 };
    });
  }
  // the finder over the whole catalogue of the mode (Empire: every region)
  out.finder = [];
  const places = Object.values(calc.paperAreas)[0].places;
  const pl = kind === "empire" ? calc.places.filter((_, i) => i % 97 === 0) : places.filter((_, i) => i % 9 === 0);
  pl.forEach((p) => [["paper1", false], ["paper1", true], ["paper2", false]].forEach(([id, kr]) => {
    const rows = calc.paperFind(p.lat, p.lon, id, 10, "sites", kr);
    out.finder.push({ lat: p.lat, lon: p.lon, method: id, kriging: kr, rows: rows.map((r) => [r.index, r.d_sigma, r.P, r.distance_km, r.in95, r.in68]) });
  }));
  PROMPT_QUERIES[key].forEach((q) => {
    const ctx = calc.paperPromptContext(q);
    out.contexts.push(ctx);
    out.prompts.push(require("./calc.js").buildPrompt(ctx));
  });
  return out;
}

const res = { queries: PROMPT_QUERIES };
Object.keys(MODES).forEach((k) => (res[k] = run(k)));
process.stdout.write(JSON.stringify(res));
