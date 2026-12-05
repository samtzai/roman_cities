#!/usr/bin/env node
/*
 * Runs the empire calculator (calc.js) on every known place and prints the results as JSON
 * (used by tests/test_empire_calculator.py to compare JavaScript with Python):
 *
 *     node calculator/check_empire.js
 *
 * Per modelled place: its own region / province ("known"), the region / province found by the
 * rule with the place left out ("rule") and the same with the region chosen by hand ("region").
 * Per place that is not modelled: what the rule says.
 */
"use strict";
const fs = require("fs");
const path = require("path");
const { EmpireCalculator } = require("./calc.js");

const dir = path.join(__dirname, "empire");
const models = JSON.parse(fs.readFileSync(path.join(dir, "models.json"), "utf8"));
const grid = new Uint8Array(fs.readFileSync(path.join(dir, models.raster.file)));
const calc = new EmpireCalculator(models, grid);

const keep = (r) => ({ region: r.region, province: r.province, modelled: r.modelled, lat: r.lat, lon: r.lon,
  lat_noprior: r.lat_noprior, lon_noprior: r.lon_noprior, radius_80: r.radius_80, radius_90: r.radius_90,
  confidence_level: r.confidence_level });

const out = { places: [], not_modelled: [] };
models.places.forEach((p, i) => {
  const rec = { name: p.name, methods: {} };
  const base = { gap: p.gap, lowConf: p.low_conf };
  for (const id of Object.keys(calc.methods)) {
    rec.methods[id] = {
      known: keep(calc.predict(id, p.ptol_lat, p.ptol_lon, { ...base, region: p.region, province: p.province })),
      rule: keep(calc.predict(id, p.ptol_lat, p.ptol_lon, { ...base, excludeIndex: i })),
      region: keep(calc.predict(id, p.ptol_lat, p.ptol_lon, { ...base, region: p.region, excludeIndex: i })),
    };
  }
  out.places.push(rec);
});
models.not_modelled.forEach((q, j) => {
  const a = calc.assign(q[0], q[1], { excludeIndex: models.places.length + j });
  out.not_modelled.push({ region: a.region, province: a.province, modelled: a.modelled, why: a.why });
});
process.stdout.write(JSON.stringify(out));
