/*
 * Ptolemy -> modern coordinates: the arithmetic of the calculator, with no DOM and no
 * dependencies. It runs in the browser (global `PtolemyCalc`) and in Node (`require`), and
 * mirrors src/calculator.py step by step; tests/test_calculator.py checks both against each other.
 */
(function (root, factory) {
  if (typeof module === "object" && module.exports) module.exports = factory();
  else root.PtolemyCalc = factory();
})(typeof self !== "undefined" ? self : this, function () {
  "use strict";

  const CENTER = [40.0, 10.0];
  const LON_SCALE = Math.cos((40.0 * Math.PI) / 180);
  const DEG = Math.PI / 180;

  // ------------------------------------------------------------------ angles
  const FRACTIONS = {
    "½": "1/2", "⅓": "1/3", "⅔": "2/3", "¼": "1/4", "¾": "3/4", "⅙": "1/6",
    "⅚": "5/6", "⅛": "1/8", "⅜": "3/8", "⅝": "5/8", "⅞": "7/8",
  };
  const NUM = "\\d+(?:\\.\\d+)?";

  /** Degrees from "7.5", "7½", "7 1/2", "36 2/3", "7 30'", "7°30'", "7:30", "7d30m", "7 30"... */
  function parseAngle(text) {
    let s = String(text).trim().replace(/−/g, "-").replace(/⁄/g, "/");
    if (!s) throw new Error("empty angle");
    const bad = () => new Error("cannot read the angle " + JSON.stringify(String(text)));
    let sign = 1;
    if (s[0] === "-") sign = -1;
    if (s[0] === "+" || s[0] === "-") s = s.slice(1).trim();
    for (const [ch, frac] of Object.entries(FRACTIONS)) s = s.split(ch).join(" " + frac + " ");
    s = s.replace(/′|’/g, "'").replace(/″|”/g, '"').replace(/º|˚/g, "°").replace(/,/g, ".");
    s = s.replace(/\s+/g, " ").trim();
    if (!s || !/^[\d\s.'"°:;+/dmsegin]*$/i.test(s)) throw bad();
    if (s.includes("/")) {
      let total = 0;
      for (const tok of s.split(/[\s+]+/).filter(Boolean)) {
        if (new RegExp("^" + NUM + "$").test(tok)) total += parseFloat(tok);
        else if (/^\d+\/\d+$/.test(tok)) {
          const [a, b] = tok.split("/").map(Number);
          if (b === 0) throw bad();
          total += a / b;
        } else throw bad();
      }
      return sign * total;
    }
    if (new RegExp("^" + NUM + "$").test(s) || /^\.\d+$/.test(s)) return sign * parseFloat(s);
    const nums = s.match(new RegExp(NUM, "g")) || [];
    if (nums.length < 1 || nums.length > 3 || /\d\.(?!\d)/.test(s)) throw bad();
    const rest = s.replace(new RegExp(NUM, "g"), "");
    if (!/^[\s'"°:;dmsegin]*$/i.test(rest)) throw bad();
    if ((nums.length > 1 && +nums[1] >= 60) || (nums.length > 2 && +nums[2] >= 60))
      throw new Error("minutes and seconds must be below 60 in " + JSON.stringify(String(text)));
    let value = parseFloat(nums[0]);
    if (nums.length > 1) value += parseFloat(nums[1]) / 60;
    if (nums.length > 2) value += parseFloat(nums[2]) / 3600;
    return sign * value;
  }

  // ------------------------------------------------------------------ UTM 30N (ETRS89)
  const F = 1 / 298.257222101, A = 6378137.0, K0 = 0.9996, LON0 = -3.0 * DEG, E0 = 500000.0;
  const N = F / (2 - F);
  const AA = (A / (1 + N)) * (1 + N ** 2 / 4 + N ** 4 / 64 + N ** 6 / 256);
  const ALPHA = [
    N / 2 - (2 * N ** 2) / 3 + (5 * N ** 3) / 16 + (41 * N ** 4) / 180 - (127 * N ** 5) / 288,
    (13 * N ** 2) / 48 - (3 * N ** 3) / 5 + (557 * N ** 4) / 1440 + (281 * N ** 5) / 630,
    (61 * N ** 3) / 240 - (103 * N ** 4) / 140 + (15061 * N ** 5) / 26880,
    (49561 * N ** 4) / 161280 - (179 * N ** 5) / 168,
    (34729 * N ** 5) / 80640,
  ];
  const BETA = [
    N / 2 - (2 * N ** 2) / 3 + (37 * N ** 3) / 96 - N ** 4 / 360 - (81 * N ** 5) / 512,
    N ** 2 / 48 + N ** 3 / 15 - (437 * N ** 4) / 1440 + (46 * N ** 5) / 105,
    (17 * N ** 3) / 480 - (37 * N ** 4) / 840 - (209 * N ** 5) / 4480,
    (4397 * N ** 4) / 161280 - (11 * N ** 5) / 504,
    (4583 * N ** 5) / 161280,
  ];
  const DELTA = [
    2 * N - (2 * N ** 2) / 3 - 2 * N ** 3 + (116 * N ** 4) / 45 + (26 * N ** 5) / 45,
    (7 * N ** 2) / 3 - (8 * N ** 3) / 5 - (227 * N ** 4) / 45 + (2704 * N ** 5) / 315,
    (56 * N ** 3) / 15 - (136 * N ** 4) / 35 - (1262 * N ** 5) / 105,
    (4279 * N ** 4) / 630 - (332 * N ** 5) / 35,
    (4174 * N ** 5) / 315,
  ];

  /** [lat, lon] degrees -> [easting, northing] km (ETRS89 / UTM 30N). */
  function toKm(lat, lon) {
    const phi = lat * DEG, lam = lon * DEG - LON0;
    const c = (2 * Math.sqrt(N)) / (1 + N), sp = Math.sin(phi);
    const t = Math.sinh(Math.atanh(sp) - c * Math.atanh(c * sp));
    const xi0 = Math.atan2(t, Math.cos(lam));
    const eta0 = Math.atanh(Math.sin(lam) / Math.sqrt(1 + t * t));
    let xi = xi0, eta = eta0;
    ALPHA.forEach((a, i) => {
      const j2 = 2 * (i + 1);
      xi += a * Math.sin(j2 * xi0) * Math.cosh(j2 * eta0);
      eta += a * Math.cos(j2 * xi0) * Math.sinh(j2 * eta0);
    });
    return [(E0 + K0 * AA * eta) / 1000, (K0 * AA * xi) / 1000];
  }

  /** [easting, northing] km -> [lat, lon] degrees. */
  function fromKm(e, n) {
    const xi = (n * 1000) / (K0 * AA), eta = (e * 1000 - E0) / (K0 * AA);
    let xi1 = xi, eta1 = eta;
    BETA.forEach((b, i) => {
      const j2 = 2 * (i + 1);
      xi1 -= b * Math.sin(j2 * xi) * Math.cosh(j2 * eta);
      eta1 -= b * Math.cos(j2 * xi) * Math.sinh(j2 * eta);
    });
    const chi = Math.asin(Math.sin(xi1) / Math.cosh(eta1));
    let phi = chi;
    DELTA.forEach((d, i) => { phi += d * Math.sin(2 * (i + 1) * chi); });
    const lam = LON0 + Math.atan2(Math.sinh(eta1), Math.cos(xi1));
    return [phi / DEG, lam / DEG];
  }

  function haversineKm(lat1, lon1, lat2, lon2) {
    const p1 = lat1 * DEG, p2 = lat2 * DEG, dp = p2 - p1, dl = (lon2 - lon1) * DEG;
    const a = Math.sin(dp / 2) ** 2 + Math.cos(p1) * Math.cos(p2) * Math.sin(dl / 2) ** 2;
    return 2 * 6371.0 * Math.asin(Math.sqrt(a));
  }

  // ------------------------------------------------------------------ calculator
  const pxy = (lat, lon) => [lat, lon * LON_SCALE];
  const dist = (a, b) => Math.sqrt((a[0] - b[0]) ** 2 + (a[1] - b[1]) ** 2);

  /** Indices of the k nearest points (stable for ties), skipping index `skip`. */
  function nearest(q, pts, k, skip) {
    const order = pts.map((p, i) => [dist(q, p), i]).filter((x) => x[1] !== skip);
    order.sort((x, y) => x[0] - y[0] || x[1] - y[1]);
    return order.slice(0, k);
  }

  class Calculator {
    /** models: parsed models.json; grid: Uint8Array of prior_grid.bin (or null). */
    constructor(models, grid) {
      this.models = models;
      this.grid = grid || null;
      this.methods = {};
      models.methods.forEach((m) => (this.methods[m.id] = m));
      this.places = models.places;
      this.placeXY = this.places.map((p) => pxy(p.ptol_lat, p.ptol_lon));
      this.refs = {};
      Object.entries(models.refs).forEach(([k, r]) => {
        this.refs[k] = { xy: r.lat.map((la, i) => pxy(la, r.lon[i])), err: r.err };
      });
      const r = models.raster;
      this.tLut = new Float64Array(256).fill(NaN);
      if (r) for (let b = 1; b < 256; b++) this.tLut[b] = r.t_min + ((b - 1) / 254) * (r.t_max - r.t_min);
    }

    /** Province of a point: majority of the k nearest known places (ties: the closest). */
    assignProvince(lat, lon, excludeIndex) {
      const near = nearest(pxy(lat, lon), this.placeXY, this.models.province_rule.k,
        excludeIndex === undefined ? -1 : excludeIndex);
      const votes = {};
      near.forEach(([, i]) => { votes[this.places[i].province] = (votes[this.places[i].province] || 0) + 1; });
      const top = Math.max(...Object.values(votes));
      for (const [, i] of near) if (votes[this.places[i].province] === top) return this.places[i].province;
      return null;
    }

    mapPoint(m, lat, lon, province) {
      const x = [1, lat - CENTER[0], lon - CENTER[1]];
      const coef = (province && m.provinces[province]) || m.global;
      return [0, 1].map((j) => x[0] * coef[0][j] + x[1] * coef[1][j] + x[2] * coef[2][j]);
    }

    radii(m, lat, lon, opts) {
      const u = m.uncertainty, ref = this.refs[m.ref];
      const near = nearest(pxy(lat, lon), ref.xy, u.k, -1);
      const dm = near.reduce((s, x) => s + x[0], 0) / near.length;
      const em = near.reduce((s, x) => s + ref.err[x[1]], 0) / near.length;
      const feats = {
        log_gap: Math.log1p(opts.gap || 0),
        log_knn: Math.log1p(dm),
        log_nbr_err: Math.log1p(em),
        is_new: opts.isNew ? 1 : 0,
        low_conf: opts.lowConf ? 1 : 0,
      };
      let z = u.intercept;
      u.features.forEach((f, i) => { z += ((feats[f] - u.mu[i]) / u.sd[i]) * u.beta[i]; });
      let scale = 1;
      if (u.adaptive) scale = Math.min(Math.max(Math.exp(z) / u.ref_scale, u.clip[0]), u.clip[1]);
      const r80 = scale * u.q["0.8"], r90 = scale * u.q["0.9"];
      const level = r90 <= u.thresholds[0] ? "alta" : r90 <= u.thresholds[1] ? "media" : "baja";
      return { radius_80: r80, radius_90: r90, confidence_level: level };
    }

    /** Terrain prior on the raster: posterior mean over land cells within radius_km. */
    applyPrior(m, lat, lon) {
      const p = m.prior, r = this.models.raster, g = this.grid;
      const c = toKm(lat, lon);
      const n = Math.floor((2 * p.radius_km) / p.step_km + 1e-9) + 1;
      const cells = [];
      for (let i = 0; i < n; i++) for (let j = 0; j < n; j++) {
        const dx = -p.radius_km + j * p.step_km, dy = -p.radius_km + i * p.step_km;
        if (Math.hypot(dx, dy) <= p.radius_km) cells.push([dx, dy]);
      }
      const sc = [], pos = [];
      let best = -Infinity;
      for (const [dx, dy] of cells) {
        const [la, lo] = fromKm(c[0] + dx, c[1] + dy);
        const row = Math.floor((r.lat_max - la) / r.d_lat), col = Math.floor((lo - r.lon_min) / r.d_lon);
        if (row < 0 || row >= r.nrows || col < 0 || col >= r.ncols) continue;
        const t = this.tLut[g[row * r.ncols + col]];
        if (Number.isNaN(t)) continue;
        const s = -(dx * dx + dy * dy) / (2 * p.sigma_km ** 2) + t;
        sc.push(s); pos.push([c[0] + dx, c[1] + dy]);
        if (s > best) best = s;
      }
      if (!sc.length) return [lat, lon];
      let sw = 0, se = 0, sn = 0;
      sc.forEach((s, i) => { const w = Math.exp(s - best); sw += w; se += pos[i][0] * w; sn += pos[i][1] * w; });
      return fromKm(se / sw, sn / sw);
    }

    /**
     * One method. opts: {province, gap, isNew, lowConf, prior (default true)}.
     * Returns {lat, lon, lat_noprior, lon_noprior, radius_80, radius_90, confidence_level, province}.
     */
    predict(id, ptolLat, ptolLon, opts) {
      opts = opts || {};
      const m = this.methods[id];
      const province = opts.province || this.assignProvince(ptolLat, ptolLon, opts.excludeIndex);
      const [la, lo] = this.mapPoint(m, ptolLat, ptolLon, province);
      let [plat, plon] = [la, lo];
      if (m.prior && opts.prior !== false) [plat, plon] = this.applyPrior(m, la, lo);
      return Object.assign(
        { id, province, lat: plat, lon: plon, lat_noprior: la, lon_noprior: lo, has_prior: !!m.prior },
        this.radii(m, ptolLat, ptolLon, opts));
    }
  }

  // ------------------------------------------------------------------ empire
  const R_EARTH = 6371.0088;
  const KM_PER_DEG = (Math.PI / 180) * R_EARTH;
  const E_CENTER = [15.0, 38.0]; // (lon, lat) centring of EmpireAffine

  /** Spherical Lambert azimuthal equal-area (km), as src/empire/projection.py. */
  function laeaForward(lat0, lon0, lat, lon) {
    const phi = lat * DEG, p0 = lat0 * DEG, dl = lon * DEG - lon0 * DEG;
    const k = Math.sqrt(2 / (1 + Math.sin(p0) * Math.sin(phi) + Math.cos(p0) * Math.cos(phi) * Math.cos(dl)));
    return [R_EARTH * k * Math.cos(phi) * Math.sin(dl),
      R_EARTH * k * (Math.cos(p0) * Math.sin(phi) - Math.sin(p0) * Math.cos(phi) * Math.cos(dl))];
  }
  function laeaInverse(lat0, lon0, xk, yk) {
    const x = xk / R_EARTH, y = yk / R_EARTH, rho = Math.hypot(x, y), p0 = lat0 * DEG;
    const c = 2 * Math.asin(Math.min(Math.max(rho / 2, 0), 1));
    const safe = rho === 0 ? 1 : rho;
    const phi = Math.asin(Math.min(Math.max(Math.cos(c) * Math.sin(p0) + (y * Math.sin(c) * Math.cos(p0)) / safe, -1), 1));
    const lam = lon0 * DEG + Math.atan2(x * Math.sin(c), rho * Math.cos(p0) * Math.cos(c) - y * Math.sin(p0) * Math.sin(c));
    return [phi / DEG, lam / DEG];
  }

  class EmpireCalculator {
    /** models: parsed empire/models.json; grid: Uint8Array of empire/prior_grids.bin. */
    constructor(models, grid) {
      this.models = models;
      this.grid = grid || null;
      this.methods = {};
      models.methods.forEach((m) => (this.methods[m.id] = m));
      this.regions = {};
      models.regions.forEach((r) => (this.regions[r.id] = r));
      this.places = models.places;
      // every known place: modelled first (indices of `places`), then the not modelled ones
      this.all = this.places.map((p) => ({ xy: pxy(p.ptol_lat, p.ptol_lon), region: p.region, province: p.province, why: -1 }))
        .concat(models.not_modelled.map((q) => ({ xy: pxy(q[0], q[1]), region: q[2], province: q[3], why: q[4] })));
      this.allXY = this.all.map((a) => a.xy);
      this.refs = {};
      Object.entries(models.refs).forEach(([k, r]) => {
        this.refs[k] = { xy: r.lat.map((la, i) => pxy(la, r.lon[i])), err: r.err };
      });
      this.lut = {};
      Object.entries(models.raster.regions).forEach(([id, d]) => {
        const t = new Float64Array(256).fill(NaN);
        for (let b = 1; b < 256; b++) t[b] = d.t_min + ((b - 1) / 254) * (d.t_max - d.t_min);
        this.lut[id] = t;
      });
    }

    /**
     * Region and province of a point. opts: {region, province, excludeIndex}.
     * `province` fixes both; `region` restricts the vote to the modelled places of that region.
     * Returns {region, province, modelled, why} (why: index of models.reasons, or -1).
     */
    assign(lat, lon, opts) {
      opts = opts || {};
      if (opts.province) {
        const r = this.models.province_region[opts.province];
        return { region: r || null, province: opts.province, modelled: !!r && !!this.regions[r], why: r ? -1 : 0 };
      }
      const q = pxy(lat, lon), k = this.models.rule.k, skip = opts.excludeIndex === undefined ? -1 : opts.excludeIndex;
      const order = [];
      this.all.forEach((a, i) => {
        if (i === skip) return;
        if (opts.region && (a.region !== opts.region || a.why >= 0)) return;
        order.push([dist(q, a.xy), i]);
      });
      order.sort((x, y) => x[0] - y[0] || x[1] - y[1]);
      const near = order.slice(0, k);
      const votes = {};
      near.forEach(([, i]) => { votes[this.all[i].province] = (votes[this.all[i].province] || 0) + 1; });
      const top = Math.max(...Object.values(votes));
      for (const [, i] of near) {
        if (votes[this.all[i].province] === top) {
          const a = this.all[i];
          return { region: a.region, province: a.province, modelled: a.why < 0 && !!this.regions[a.region], why: a.why };
        }
      }
      return null;
    }

    /** [lat, lon] of the map of method m in region / province (empire map if neither is fitted). */
    mapPoint(m, lat, lon, region, province) {
      const x = [1, lon - E_CENTER[0], lat - E_CENTER[1]];
      const apply = (b) => [0, 1].map((j) => x[0] * b[0][j] + x[1] * b[1][j] + x[2] * b[2][j]);
      const rb = region && m.regions[region];
      if (!rb) { const g = apply(m.global); return [g[1], g[0]]; }
      const pb = m.provinces[region + "|" + province] || rb;
      const [bx, by] = apply(pb);
      const c = this.regions[region].centre;
      return laeaInverse(c[0], c[1], bx * KM_PER_DEG, by * KM_PER_DEG);
    }

    /** Terrain prior of the region on its raster (nearest cell; sea / outside = excluded). */
    applyPrior(m, lat, lon, region) {
      const p = m.prior, d = this.models.raster.regions[region], sigma = p.sigma_km[region];
      if (!d || sigma === undefined) return [lat, lon];
      const c0 = this.regions[region].centre, t = this.lut[region];
      const c = laeaForward(c0[0], c0[1], lat, lon);
      const n = Math.floor((2 * p.radius_km) / p.step_km + 1e-9) + 1;
      const sc = [], pos = [];
      let best = -Infinity;
      for (let i = 0; i < n; i++) for (let j = 0; j < n; j++) {
        const dx = -p.radius_km + j * p.step_km, dy = -p.radius_km + i * p.step_km;
        if (Math.hypot(dx, dy) > p.radius_km) continue;
        const [la, lo] = laeaInverse(c0[0], c0[1], c[0] + dx, c[1] + dy);
        const row = Math.floor((d.lat_max - la) / d.d_lat), col = Math.floor((lo - d.lon_min) / d.d_lon);
        if (row < 0 || row >= d.nrows || col < 0 || col >= d.ncols) continue;
        const tv = t[this.grid[d.offset + row * d.ncols + col]];
        if (Number.isNaN(tv)) continue;
        const s = -(dx * dx + dy * dy) / (2 * sigma ** 2) + tv;
        sc.push(s); pos.push([c[0] + dx, c[1] + dy]);
        if (s > best) best = s;
      }
      if (!sc.length) return [lat, lon];
      let sw = 0, se = 0, sn = 0;
      sc.forEach((s, i) => { const w = Math.exp(s - best); sw += w; se += pos[i][0] * w; sn += pos[i][1] * w; });
      return laeaInverse(c0[0], c0[1], se / sw, sn / sw);
    }

    /**
     * One method. opts: {region, province, excludeIndex, gap, lowConf, prior (default true)}.
     * Not modelled points get modelled=false and no position.
     */
    predict(id, ptolLat, ptolLon, opts) {
      opts = opts || {};
      const m = this.methods[id];
      const a = this.assign(ptolLat, ptolLon, opts);
      const out = { id, region: a.region, province: a.province, modelled: a.modelled, why: a.why, has_prior: !!m.prior };
      if (!a.modelled) return out;
      const [la, lo] = this.mapPoint(m, ptolLat, ptolLon, a.region, a.province);
      let [plat, plon] = [la, lo];
      if (m.prior && opts.prior !== false) [plat, plon] = this.applyPrior(m, la, lo, a.region);
      return Object.assign(out, { lat: plat, lon: plon, lat_noprior: la, lon_noprior: lo },
        Calculator.prototype.radii.call(this, m, ptolLat, ptolLon, opts));
    }
  }

  return { Calculator, EmpireCalculator, parseAngle, toKm, fromKm, haversineKm, laeaForward, laeaInverse, CENTER, LON_SCALE };
});
