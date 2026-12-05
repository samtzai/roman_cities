#!/usr/bin/env node
/*
 * Runs the Ptolemy-grid code of calc.js (ptolemyGrid of both calculators) and prints the polylines as JSON
 * (tests/test_grid.py compares them with src/grid.py through Calculator.ptolemy_grid):
 *
 *     node calculator/check_grid.js
 *
 * Per mode and method: the lines every 1 degree (and every 0.5 degree for the Hispania methods);
 * clipped points are null.
 */
"use strict";
const fs = require("fs");
const path = require("path");
const { Calculator, EmpireCalculator, GRID } = require("./calc.js");

function load(mode) {
  const dir = mode === "empire" ? path.join(__dirname, "empire") : __dirname;
  const models = JSON.parse(fs.readFileSync(path.join(dir, "models.json"), "utf8"));
  const grid = new Uint8Array(fs.readFileSync(path.join(dir, models.raster.file)));
  return mode === "empire" ? new EmpireCalculator(models, grid) : new Calculator(models, grid);
}
const cut = (a) => a.map((x) => (Number.isNaN(x) ? null : x));

const out = { constants: GRID, hispania: {}, empire: {} };
for (const mode of ["hispania", "empire"]) {
  const calc = load(mode);
  for (const id of Object.keys(calc.methods)) {
    const steps = mode === "hispania" ? [1, 0.5] : [1];
    out[mode][id] = {};
    for (const step of steps) {
      out[mode][id][step] = calc.ptolemyGrid(id, step).map((l) => ({
        kind: l.kind, value: l.value, where: l.province || l.region, lat: cut(l.lat), lon: cut(l.lon),
      }));
    }
  }
}
process.stdout.write(JSON.stringify(out));
