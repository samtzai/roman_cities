#!/usr/bin/env node
/*
 * Runs calc.js on the 241 known places and prints the results as JSON (used by
 * tests/test_calculator.py to compare JavaScript with Python):
 *
 *     node calculator/check.js
 */
"use strict";
const fs = require("fs");
const path = require("path");
const { Calculator, parseAngle } = require("./calc.js");

const dir = __dirname;
const models = JSON.parse(fs.readFileSync(path.join(dir, "models.json"), "utf8"));
const grid = new Uint8Array(fs.readFileSync(path.join(dir, models.raster.file)));
const calc = new Calculator(models, grid);

const out = { places: [], parse: [] };
models.places.forEach((p, i) => {
  const rec = { name: p.name, methods: {} };
  for (const id of Object.keys(calc.methods)) {
    const base = { gap: p.gap, isNew: !p.original, lowConf: p.low_conf };
    const known = calc.predict(id, p.ptol_lat, p.ptol_lon, { ...base, province: p.province });
    const rule = calc.predict(id, p.ptol_lat, p.ptol_lon, { ...base, excludeIndex: i });
    rec.methods[id] = { known, rule };
  }
  out.places.push(rec);
});
for (const [text] of JSON.parse(fs.readFileSync(path.join(dir, "parse_cases.json"), "utf8"))) {
  let value = null;
  try { value = parseAngle(text); } catch (e) { value = null; }
  out.parse.push([text, value]);
}
process.stdout.write(JSON.stringify(out));
