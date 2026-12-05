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


  // ------------------------------------------------------------------ candidates, inverse, prompt
  // Mirrors src/candidates.py (tests/test_candidates.py runs calculator/check_candidates.js).
  const PLEIADES_URL = "https://pleiades.stoa.org/places/";
  const SITE_TYPES = ["city", "port"];
  const KM_PER_DEG_LAT = (Math.PI / 180) * 6371.0088;
  const FRACTIONS_12 = ["", "1/12", "⅙", "¼", "⅓", "⅓ 1/12", "½", "½ 1/12", "⅔", "½ ¼", "½ ⅓", "⅔ ¼"];
  const PROMPT_URL_MAX = 8000;
  const EMP_LABEL = { global: "One map for the empire", region: "One map per region", province_pooled: "Per province, pooled" };

  /** Degrees to 1/12 (5') in Ptolemy's style: 7.75 -> "7½ ¼". */
  function ptolemyText(x) {
    const sign = x < 0 ? "-" : "";
    const k = Math.floor(Math.abs(x) * 12 + 0.5 + 1e-9);
    const deg = Math.floor(k / 12), f = FRACTIONS_12[k % 12];
    if (!f) return sign + deg;
    return /^\d/.test(f) ? `${sign}${deg} ${f}` : `${sign}${deg}${f}`;
  }
  const fixed = (x, d) => (x === null || x === undefined || Number.isNaN(x) ? "-" : x.toFixed(d));
  const pleiadesUrl = (pid) => (pid === null || pid === undefined || pid === "" || pid === -1 ? "" : PLEIADES_URL + pid);

  /** Smallest conformal level (0.01..0.99) whose circle contains a site at d / s = score; NaN above 99 %. */
  function smallestLevel(score, calQ) {
    for (let i = 0; i < calQ.length; i++) if (calQ[i] >= score) return (i + 1) / 100;
    return NaN;
  }

  class CandidateCatalogue {
    /** data: parsed candidates.json. */
    constructor(data) {
      this.data = data;
      const e = data.entries, id = data.idents;
      this.n = e.id.length;
      this.entries = e.id.map((cid, i) => {
        const k = e.ident[i], idn = k >= 0 ? id[k] : null;
        return {
          catalogue_id: cid, name: e.name[i], ptol_lon: e.plon[i], ptol_lat: e.plat[i],
          recension: data.recensions[e.rec[i]], province: data.provinces[e.prov[i]],
          region: e.reg[i] >= 0 ? data.regions[e.reg[i]] : null, feature_type: data.types[e.type[i]],
          known: e.known[i], gap: e.gap[i], site: e.site[i], identified: !!idn,
          identification: idn ? idn[0] : "", ident_lat: idn ? idn[1] : NaN, ident_lon: idn ? idn[2] : NaN,
          pleiades: idn ? idn[3] : "", ident_confidence: idn ? idn[4] : "",
        };
      });
      this.pred = data.pred;
      this.knownEntry = {};
      this.entries.forEach((x, i) => { if (x.known >= 0 && !(x.known in this.knownEntry)) this.knownEntry[x.known] = i; });
    }

    /** Top n entries for a modern site with method m (record of models.json). types: "sites" | "all". */
    find(lat, lon, m, n, types, override, drop) {
      const p = this.pred[m.id], u = m.uncertainty, q80 = u.q["0.8"], q90 = u.q["0.9"];
      const dropSet = new Set(drop || []);
      const rows = [];
      for (let i = 0; i < this.n; i++) {
        const e = this.entries[i];
        if ((types || "sites") === "sites" && !SITE_TYPES.includes(e.feature_type)) continue;
        if (dropSet.has(i)) continue;
        let la = p.lat[i], lo = p.lon[i];
        if (override && override[i]) [la, lo] = override[i];
        const d = haversineKm(lat, lon, la, lo);
        rows.push({ index: i, d, score: d / p.s[i], la, lo });
      }
      rows.sort((a, b) => a.score - b.score || a.index - b.index);
      return rows.slice(0, n === undefined ? 10 : n).map((r, k) => {
        const e = this.entries[r.index], s = p.s[r.index], level = smallestLevel(r.score, u.cal_q);
        return Object.assign({ rank: k + 1, index: r.index }, e, {
          pred_lat: r.la, pred_lon: r.lo, distance_km: r.d, radius_80: s * q80, radius_90: s * q90,
          d_over_r90: r.d / (s * q90), level,
          in80: !Number.isNaN(level) && level <= 0.8 + 1e-9, in90: !Number.isNaN(level) && level <= 0.9 + 1e-9,
          ptol_lon_text: ptolemyText(e.ptol_lon), ptol_lat_text: ptolemyText(e.ptol_lat), pleiades_url: pleiadesUrl(e.pleiades),
        });
      });
    }
  }

  /** Image of a circle (semi-axes sx, sy) through the 2x2 inverse map mInv: half-widths, axes, angle. */
  function ellipse(mInv, sx, sy) {
    const m = [[mInv[0][0] * sx, mInv[0][1] * sy], [mInv[1][0] * sx, mInv[1][1] * sy]];
    const c00 = m[0][0] ** 2 + m[0][1] ** 2, c11 = m[1][0] ** 2 + m[1][1] ** 2, c01 = m[0][0] * m[1][0] + m[0][1] * m[1][1];
    const tr = c00 + c11, det = c00 * c11 - c01 ** 2, disc = Math.sqrt(Math.max((tr * tr) / 4 - det, 0));
    const l1 = tr / 2 + disc, l2 = Math.max(tr / 2 - disc, 0);
    return { pm_lon: Math.sqrt(c00), pm_lat: Math.sqrt(c11), semi_major: Math.sqrt(l1), semi_minor: Math.sqrt(l2),
      angle: (0.5 * Math.atan2(2 * c01, c00 - c11)) / DEG };
  }
  function solve2(a, b) {
    const det = a[0][0] * a[1][1] - a[0][1] * a[1][0];
    return [(a[1][1] * b[0] - a[0][1] * b[1]) / det, (-a[1][0] * b[0] + a[0][0] * b[1]) / det];
  }
  function inv2(a) {
    const det = a[0][0] * a[1][1] - a[0][1] * a[1][0];
    return [[a[1][1] / det, -a[0][1] / det], [-a[1][0] / det, a[0][0] / det]];
  }
  /** Index carrying the majority of the k nearest reference points (great-circle; ties: closest). */
  function modernVote(lat, lon, refLat, refLon, labels, k, exclude) {
    const order = [];
    for (let i = 0; i < refLat.length; i++) order.push([i === exclude ? Infinity : haversineKm(lat, lon, refLat[i], refLon[i]), i]);
    order.sort((x, y) => x[0] - y[0] || x[1] - y[1]);
    const near = order.slice(0, k), votes = {};
    near.forEach(([, i]) => { votes[labels[i]] = (votes[labels[i]] || 0) + 1; });
    const top = Math.max(...Object.values(votes));
    for (const [, i] of near) if (votes[labels[i]] === top) return i;
    return -1;
  }

  const pct = (x) => (x === null || x === undefined ? "-" : `${(100 * x).toFixed(1)} %`);
  const siteText = (s) => `${s.name} (${fixed(s.km, 0)} km)${s.pleiades ? ` <${s.pleiades}>` : ""}`;

  /** Self-contained prompt for a large language model (same text as src/candidates.py build_prompt). */
  function buildPrompt(ctx) {
    const L = [];
    const add = (s) => L.push(s);
    add("You are helping a researcher interpret the output of the Ptolemy calculator (roman_cities), a statistical correction of the coordinates in Claudius Ptolemy's Geography (2nd century AD) into modern latitude and longitude.");
    add("");
    add("## Rules for your answer");
    add("1. Rely ONLY on the data in this prompt and on the sources listed under Sources.");
    add("2. Do not invent identifications, places, coordinates, excavations or bibliographic references. Do not cite any work that is not listed under Sources; if another source could help, say what to look for instead of citing it.");
    add("3. Model positions are statistical estimates with the uncertainty given (80 % and 90 % radii, calibrated so that about 80 % / 90 % of real sites fall inside). Say explicitly how uncertain each statement is.");
    add("4. A candidate is a hypothesis, not an identification: being inside a circle means 'compatible with Ptolemy's coordinates', nothing more. Many unidentified entries can be compatible with the same site.");
    add("5. End with a short list of what the researcher should verify (e.g. the Pleiades pages, the catalogue entry and both recensions, epigraphy, archaeology of the site).");
    add("");
    add("## The model");
    add(`Area: ${ctx.area}. Correction: affine maps fitted on ${ctx.n_known} places whose real site is known; an optional terrain prior moves an estimate towards low, flat land. Errors and coverage below are leave-one-out (each place left out of the fit).`);
    ctx.methods.forEach((m) => add(`- ${m.label}: mean error ${fixed(m.mae_km, 1)} km, 80 % / 90 % circles cover ${pct(m.cov80)} / ${pct(m.cov90)}.`));
    add(`Terrain prior applied: ${ctx.prior_on ? "yes" : "no"}.`);
    add("");
    add("## Query");
    if (ctx.name) add(`Place name given by the user: ${ctx.name}`);
    const fw = ctx.forward, md = ctx.modern;
    if (fw) {
      const where = fw.region_name ? `${fw.region_name} / ${fw.province}` : fw.province;
      add(`Ptolemy's coordinates: longitude ${fixed(fw.ptol_lon, 4)} (${ptolemyText(fw.ptol_lon)}), latitude ${fixed(fw.ptol_lat, 4)} (${ptolemyText(fw.ptol_lat)}).`);
      add(`Province used by the maps: ${where} (${fw.how}).`);
    }
    if (md) add(`Modern position: latitude ${fixed(md.lat, 4)}, longitude ${fixed(md.lon, 4)}.`);
    if (fw) {
      add("");
      add("## Result 1: Ptolemy's coordinates -> modern position");
      if (fw.not_modelled) add(`Not modelled: ${fw.not_modelled}.`);
      fw.results.forEach((r) => add(`- ${r.label}: latitude ${fixed(r.lat, 4)}, longitude ${fixed(r.lon, 4)}; 80 % radius ${fixed(r.r80, 0)} km, 90 % radius ${fixed(r.r90, 0)} km, confidence ${r.level}; nearest known site ${siteText(r.nearest)}.`));
    }
    if (md) {
      if (md.not_modelled) { add(""); add(`The modern position is not covered by the model: ${md.not_modelled}.`); }
      if (md.nearest && md.nearest.length) {
        add(""); add("## Known sites nearest to the modern position (identified Ptolemy places)");
        md.nearest.forEach((s) => add(`- ${siteText(s)}`));
      }
      const cand = md.candidates;
      if (cand) {
        add("");
        add(`## Result 2: candidate Ptolemy entries for the modern position (method: ${cand.label}; search space: ${cand.space})`);
        add("Each catalogue entry was converted with the method; entries are ranked by distance to the site divided by the entry's own radius. 'level' = smallest calibrated circle that contains the site (lower = more compatible).");
        cand.rows.forEach((r) => {
          const ident = r.identified ? `identified as ${r.identification}` + (r.pleiades_url ? ` <${r.pleiades_url}>` : "") : "not identified";
          const lvl = r.level === null ? "> 99 %" : `${fixed(100 * r.level, 0)} %`;
          add(`${r.rank}. ${r.name} [${r.catalogue_id}, ${r.province}, ${r.feature_type.replace(/_/g, " ")}]: Ptolemy ${r.ptol_lon_text} / ${r.ptol_lat_text} (${r.recension}); predicted at ${fixed(r.pred_lat, 4)}, ${fixed(r.pred_lon, 4)}; ${fixed(r.distance_km, 0)} km from the site, ${fixed(r.d_over_r90, 2)} x its 90 % radius (${fixed(r.radius_90, 0)} km), level ${lvl}; ${ident}.`);
        });
      }
      const inv = md.inverse;
      if (inv && inv.length) {
        add("");
        add("## Result 3: literal inverse (where Ptolemy would have put the modern position)");
        add("Affine map solved for Ptolemy's coordinates, without the terrain prior; the range is the 90 % radius carried back through the map (approximate).");
        inv.forEach((r) => add(`- ${r.label} (${r.where}): longitude ${fixed(r.ptol_lon, 2)} (${ptolemyText(r.ptol_lon)}) +/- ${fixed(r.pm_lon, 2)}, latitude ${fixed(r.ptol_lat, 2)} (${ptolemyText(r.ptol_lat)}) +/- ${fixed(r.pm_lat, 2)} degrees.`));
      }
    }
    add("");
    add("## Sources");
    add("- Ptolemaic coordinates and catalogue numbers (book.chapter.section.entry): Grasshoff, G. & Defaux, O. (2019), Catalog of Ptolemy's Geography, main books, Zenodo, doi:10.5281/zenodo.3585758.");
    add("- Identifications: Hotham, T. (2026), Ptolemy's world, measured, https://github.com/Tristan-Hotham/ptolemy (doi:10.5281/zenodo.23882603); Pleiades gazetteer, https://pleiades.stoa.org (links above).");
    add("- Model and calculator: Romera, J. M., Alvarez, I. & Picon, A. (2026), roman_cities (software), https://github.com/samtzai/roman_cities; paper in preparation, Journal of Archaeological Science.");
    add("");
    add("## Question");
    add(ctx.question || defaultQuestion(ctx));
    return L.join("\n");
  }
  function defaultQuestion(ctx) {
    if (ctx.modern && ctx.modern.candidates)
      return "Using only the data above, which of these Ptolemy entries could plausibly be the ancient name of the site at the modern position, how strong is each case, and what should I check to confirm or reject them?";
    return "Using only the data above, where did this place most plausibly lie, how uncertain is that, and what should I check to identify it?";
  }
  /** Prefilled chatgpt.com / claude.ai links, only when short enough. */
  function promptLinks(prompt) {
    const q = encodeURIComponent(prompt), out = {};
    [["chatgpt", "https://chatgpt.com/?q="], ["claude", "https://claude.ai/new?q="]].forEach(([k, base]) => {
      if (base.length + q.length <= PROMPT_URL_MAX) out[k] = base + q;
    });
    return out;
  }
  function candidateRows(rows) {
    return rows.map((r) => ({
      rank: r.rank, catalogue_id: r.catalogue_id, name: r.name, province: r.province, feature_type: r.feature_type,
      ptol_lon_text: r.ptol_lon_text, ptol_lat_text: r.ptol_lat_text, recension: r.recension, pred_lat: r.pred_lat,
      pred_lon: r.pred_lon, distance_km: r.distance_km, d_over_r90: r.d_over_r90, radius_90: r.radius_90,
      identified: r.identified, identification: r.identification, pleiades_url: r.pleiades_url,
      level: Number.isNaN(r.level) ? null : r.level,
    }));
  }

  /** Candidate finder, inverse and prompt on both calculators (src/candidates.py CandidateTools). */
  const CandidateTools = {
    setCatalogue(data) { this.catalogue = new CandidateCatalogue(data); return this.catalogue; },
    isEmpire() { return this instanceof EmpireCalculator; },
    methodLabel(id) {
      const m = this.methods[id];
      if (this.isEmpire()) return (EMP_LABEL[m.cell.model] || m.label) + (m.prior ? " + terrain prior" : "");
      return m.label[0].toUpperCase() + m.label.slice(1);
    },
    knownPleiades(i) {
      const e = this.catalogue.knownEntry[i];
      return e === undefined ? "" : pleiadesUrl(this.catalogue.entries[e].pleiades);
    },
    nearestKnown(lat, lon, n, skip) {
      const order = this.places.map((p, i) => [i === skip ? Infinity : haversineKm(lat, lon, p.lat, p.lon), i]);
      order.sort((x, y) => x[0] - y[0] || x[1] - y[1]);
      return order.slice(0, n || 1).map(([d, i]) => ({ name: this.places[i].name, km: d, pleiades: this.knownPleiades(i), index: i }));
    },
    findCandidates(lat, lon, method, n, types) {
      return this.catalogue.find(lat, lon, this.methods[method || "best"], n === undefined ? 10 : n, types || "sites");
    },
    modernReference() {
      const P = this.places, ref = { lat: P.map((p) => p.lat), lon: P.map((p) => p.lon), province: P.map((p) => p.province),
        region: P.map((p) => p.region || null), why: P.map(() => -1) };
      if (this.isEmpire()) (this.catalogue.data.outside || []).forEach((o) => {
        ref.lat.push(o[0]); ref.lon.push(o[1]); ref.region.push(o[2]); ref.province.push(o[3]); ref.why.push(o[4]);
      });
      return ref;
    },
    /** Province (and region) of a modern point: majority of its k nearest known places. */
    assignModern(lat, lon, exclude) {
      const ref = this.modernReference();
      const j = modernVote(lat, lon, ref.lat, ref.lon, ref.province, this.catalogue.data.rule_modern.k, exclude === undefined ? -1 : exclude);
      return { region: ref.region[j], province: ref.province[j], modelled: ref.why[j] < 0, why: ref.why[j] };
    },
    inverseAssignment(lat, lon, opts) {
      opts = opts || {};
      if (opts.province) {
        if (!this.isEmpire()) return { region: null, province: opts.province, modelled: true, why: -1 };
        const r = this.models.province_region[opts.province];
        return { region: r, province: opts.province, modelled: !!this.regions[r], why: -1 };
      }
      if (this.isEmpire() && opts.region) {
        const ref = this.modernReference(), idx = [];
        ref.region.forEach((r, i) => { if (r === opts.region && ref.why[i] < 0) idx.push(i); });
        const k = modernVote(lat, lon, idx.map((i) => ref.lat[i]), idx.map((i) => ref.lon[i]), idx.map((i) => ref.province[i]), this.catalogue.data.rule_modern.k, -1);
        return { region: opts.region, province: ref.province[idx[k]], modelled: true, why: -1 };
      }
      return this.assignModern(lat, lon);
    },
    /** [P, offset, target, centre, [sx, sy]] of the forward map: P maps (dlon, dlat) of Ptolemy to the target frame. */
    affineParts(m, lat, lon, a) {
      if (!this.isEmpire()) {
        const c = (a.province && m.provinces[a.province]) || m.global;
        return [[[c[2][1], c[1][1]], [c[2][0], c[1][0]]], [c[0][1], c[0][0]], [lon, lat], CENTER.slice().reverse(),
          [1 / (KM_PER_DEG_LAT * Math.cos(lat * DEG)), 1 / KM_PER_DEG_LAT]];
      }
      const r = a.region;
      if (!m.regions[r]) {
        const b = m.global;
        return [[[b[1][0], b[2][0]], [b[1][1], b[2][1]]], b[0], [lon, lat], E_CENTER, [1 / (KM_PER_DEG * Math.cos(lat * DEG)), 1 / KM_PER_DEG]];
      }
      const b = m.provinces[r + "|" + a.province] || m.regions[r];
      const c = this.regions[r].centre, xy = laeaForward(c[0], c[1], lat, lon);
      return [[[b[1][0], b[2][0]], [b[1][1], b[2][1]]], b[0], [xy[0] / KM_PER_DEG, xy[1] / KM_PER_DEG], E_CENTER, [1 / KM_PER_DEG, 1 / KM_PER_DEG]];
    },
    /** Literal inverse per method (affine part, no prior). opts: {province, region}. */
    inverse(lat, lon, ids, opts) {
      const a = this.inverseAssignment(lat, lon, opts);
      return (ids || Object.keys(this.methods)).map((id) => {
        const m = this.methods[id], rec = { method: id, region: a.region, province: a.province, modelled: !!a.modelled };
        if (!a.modelled) return rec;
        const [P, off, target, centre, [sx, sy]] = this.affineParts(m, lat, lon, a);
        const v = solve2(P, [target[0] - off[0], target[1] - off[1]]);
        const plon = v[0] + centre[0], plat = v[1] + centre[1];
        const r90 = Calculator.prototype.radii.call(this, m, plat, plon, {}).radius_90;
        return Object.assign(rec, { ptol_lon: plon, ptol_lat: plat, radius_90: r90, ptol_lon_text: ptolemyText(plon), ptol_lat_text: ptolemyText(plat) },
          ellipse(inv2(P), r90 * sx, r90 * sy));
      });
    },
    areaText() {
      return this.isEmpire() ? `Roman Empire (${Object.keys(this.regions).length} regional maps of the Geography)` : "Roman Hispania (Baetica, Lusitania, Tarraconensis)";
    },
    whereText(region, province) {
      return this.isEmpire() && this.regions[region] ? `${this.regions[region].name} / ${province}` : String(province);
    },
    notModelledText(a) {
      if (!this.isEmpire()) return "outside the area of the model";
      const why = a.why >= 0 && a.why < this.models.reasons.length ? this.models.reasons[a.why] : "not modelled";
      return `nearest known places are in ${a.region} (${a.province}), ${why}`;
    },
    /**
     * Context of the prompt. q: {ptolemy: [lon, lat], modern: [lat, lon], methods, prior, name, question,
     * candidateMethod, n, types, forwardOpts, forwardResults, how, skipKnown, inverseOpts}.
     */
    promptContext(q) {
      const ids = q.methods || Object.keys(this.methods), prior = q.prior !== false;
      const ctx = {
        area: this.areaText(), n_known: this.places.length,
        methods: ids.map((id) => { const lm = this.methods[id].loo_metrics || {};
          return { label: this.methodLabel(id), mae_km: lm.mae_km === undefined ? null : lm.mae_km,
            cov80: lm.coverage_80 === undefined ? null : lm.coverage_80, cov90: lm.coverage_90 === undefined ? null : lm.coverage_90 }; }),
        prior_on: prior, name: q.name || "", question: q.question || "", forward: null, modern: null,
      };
      if (q.ptolemy) {
        const [plon, plat] = q.ptolemy, opts = Object.assign({ prior }, q.forwardOpts || {});
        const res = q.forwardResults || ids.map((id) => ({ id, ...this.predict(id, plat, plon, opts) }));
        const r0 = res[0];
        const fw = { ptol_lon: plon, ptol_lat: plat, province: r0.province,
          region_name: this.isEmpire() && this.regions[r0.region] ? this.regions[r0.region].name : null,
          how: q.how || "automatic: majority of the 5 nearest known places in Ptolemy's frame", not_modelled: null, results: [] };
        if (this.isEmpire() && !r0.modelled) fw.not_modelled = this.notModelledText(r0);
        else res.forEach((r) => {
          const near = this.nearestKnown(r.lat, r.lon, 1, q.skipKnown)[0];
          fw.results.push({ label: this.methodLabel(r.id), lat: r.lat, lon: r.lon, r80: r.radius_80, r90: r.radius_90,
            level: r.confidence_level, nearest: { name: near.name, km: near.km, pleiades: near.pleiades } });
        });
        ctx.forward = fw;
      }
      if (q.modern) {
        const [lat, lon] = q.modern, types = q.types || "sites", cm = q.candidateMethod || "best";
        const md = { lat, lon, not_modelled: null };
        md.nearest = this.nearestKnown(lat, lon, 3).map((s) => ({ name: s.name, km: s.km, pleiades: s.pleiades }));
        const a = this.assignModern(lat, lon);
        if (!a.modelled) md.not_modelled = this.notModelledText(a);
        else {
          const rows = this.findCandidates(lat, lon, cm, q.n === undefined ? 10 : q.n, types);
          md.candidates = { label: this.methodLabel(cm), space: types === "sites" ? "settlements and ports" : "all point features", rows: candidateRows(rows) };
          md.inverse = this.inverse(lat, lon, ids, q.inverseOpts).map((r) => ({ label: this.methodLabel(r.method), where: this.whereText(r.region, r.province),
            ptol_lon: r.ptol_lon, ptol_lat: r.ptol_lat, pm_lon: r.pm_lon, pm_lat: r.pm_lat }));
        }
        ctx.modern = md;
      }
      return ctx;
    },
    llmPrompt(q) { return buildPrompt(this.promptContext(q)); },
  };
  // ------------------------------------------------------------------ Ptolemy's graticule
  // Same lines and clipping as src/grid.py (and the figures 2b_the_grid): see there.
  const GRID = {
    hispaniaLons: [2, 21], hispaniaLats: [35, 46], lonSpan: [1, 23], latSpan: [34, 47], dense: 0.1, majorEvery: 5, hullKm: 100,
    iberia: [[-10.0, 35.95], [-5.0, 35.95], [-2.0, 36.6], [0.5, 37.5], [4.6, 38.5], [4.6, 42.43], [3.17, 42.43], [1.72, 42.5],
      [0.66, 42.84], [-0.75, 42.95], [-1.45, 43.27], [-1.79, 43.39], [-1.79, 44.5], [-10.0, 44.5]],
  };
  const degreeRange = (lo, hi, step) => {
    const n = Math.round((hi - lo) / step), out = [];
    for (let i = 0; i <= n; i++) out.push(lo + step * i);
    return out;
  };
  function graticule(lons, lats, lonSpan, latSpan, dense) {
    const latS = degreeRange(latSpan[0], latSpan[1], dense), lonS = degreeRange(lonSpan[0], lonSpan[1], dense), out = [];
    lons.forEach((lo) => out.push({ kind: "lon", value: lo, plon: latS.map(() => lo), plat: latS }));
    lats.forEach((la) => out.push({ kind: "lat", value: la, plon: lonS, plat: lonS.map(() => la) }));
    return out;
  }
  function inPolygon(x, y, poly) {
    let inside = false;
    for (let i = 0, n = poly.length; i < n; i++) {
      const [x0, y0] = poly[i], [x1, y1] = poly[(i + 1) % n];
      if ((y0 > y) !== (y1 > y) && x < ((x1 - x0) * (y - y0)) / (y1 - y0) + x0) inside = !inside;
    }
    return inside;
  }
  function convexHull(pts) {
    const key = new Map();
    pts.forEach((p) => key.set(p[0] + "," + p[1], p));
    const s = [...key.values()].sort((a, b) => a[0] - b[0] || a[1] - b[1]);
    if (s.length < 3) return s;
    const half = (list) => {
      const h = [];
      for (const p of list) {
        while (h.length >= 2 && (h[h.length - 1][0] - h[h.length - 2][0]) * (p[1] - h[h.length - 2][1]) -
          (h[h.length - 1][1] - h[h.length - 2][1]) * (p[0] - h[h.length - 2][0]) <= 0) h.pop();
        h.push(p);
      }
      return h;
    };
    const lo = half(s), up = half(s.slice().reverse());
    return lo.slice(0, -1).concat(up.slice(0, -1));
  }
  function distToHull(p, hull) {
    if (hull.length < 3) return Math.min(...hull.map((h) => Math.hypot(p[0] - h[0], p[1] - h[1])));
    if (inPolygon(p[0], p[1], hull)) return 0;
    let best = Infinity;
    for (let i = 0; i < hull.length; i++) {
      const a = hull[i], b = hull[(i + 1) % hull.length], abx = b[0] - a[0], aby = b[1] - a[1];
      const t = Math.min(Math.max(((p[0] - a[0]) * abx + (p[1] - a[1]) * aby) / Math.max(abx * abx + aby * aby, 1e-300), 0), 1);
      best = Math.min(best, Math.hypot(p[0] - a[0] - t * abx, p[1] - a[1] - t * aby));
    }
    return best;
  }
  /** Runs of consecutive drawn points ([lat, lon] lists) of a grid line (NaN = clipped). */
  function gridSegments(line) {
    const segs = [];
    let cur = [];
    line.lat.forEach((la, i) => {
      if (Number.isNaN(la)) { if (cur.length > 1) segs.push(cur); cur = []; } else cur.push([la, line.lon[i]]);
    });
    if (cur.length > 1) segs.push(cur);
    return segs;
  }

  const GridTools = {
    /** Hispania: polylines {kind, value, province, lat[], lon[]} (NaN = clipped), as Calculator.ptolemy_grid. */
    ptolemyGrid(method, step) {
      step = step || 1;
      if (this.isEmpire()) return this.ptolemyGridEmpire(method, step);
      const m = this.methods[method], G = GRID;
      const provs = Object.keys(m.provinces).length ? [...new Set(this.places.map((p) => p.province))].sort() : [null];
      if (!this.siteKm) this.siteKm = this.places.map((p) => toKm(p.lat, p.lon));
      const r = this.models.raster, g = this.grid;
      const isLand = (la, lo) => {
        if (!g) return true;
        const row = Math.floor((r.lat_max - la) / r.d_lat), col = Math.floor((lo - r.lon_min) / r.d_lon);
        return row >= 0 && row < r.nrows && col >= 0 && col < r.ncols && g[row * r.ncols + col] > 0;
      };
      const out = [];
      graticule(degreeRange(G.hispaniaLons[0], G.hispaniaLons[1], step), degreeRange(G.hispaniaLats[0], G.hispaniaLats[1], step),
        G.lonSpan, G.latSpan, G.dense).forEach((ln) => {
        provs.forEach((prov) => {
          const lat = [], lon = [];
          let any = false;
          ln.plat.forEach((pla, i) => {
            const [la, lo] = this.mapPoint(m, pla, ln.plon[i], prov);
            let keep = isLand(la, lo) && inPolygon(lo, la, G.iberia);
            if (keep && prov !== null) {
              const c = toKm(la, lo);
              let bi = -1, bd = Infinity;
              this.siteKm.forEach((s, j) => { const d = (c[0] - s[0]) ** 2 + (c[1] - s[1]) ** 2; if (d < bd) { bd = d; bi = j; } });
              keep = this.places[bi].province === prov;
            }
            any = any || keep;
            lat.push(keep ? la : NaN); lon.push(keep ? lo : NaN);
          });
          if (any) out.push({ kind: ln.kind, value: ln.value, province: prov || "all", lat, lon });
        });
      });
      return out;
    },
    /** Empire: per modelled region, as EmpireCalculator.ptolemy_grid ({..., region}). */
    ptolemyGridEmpire(method, step) {
      const m = this.methods[method], G = GRID, out = [];
      Object.keys(this.regions).forEach((rid) => {
        const c0 = this.regions[rid].centre;
        const pl = this.places.filter((p) => p.region === rid);
        const lon0 = Math.floor(Math.min(...pl.map((p) => p.ptol_lon))), lon1 = Math.ceil(Math.max(...pl.map((p) => p.ptol_lon)));
        const lat0 = Math.floor(Math.min(...pl.map((p) => p.ptol_lat))), lat1 = Math.ceil(Math.max(...pl.map((p) => p.ptol_lat)));
        const hull = convexHull(pl.map((p) => laeaForward(c0[0], c0[1], p.lat, p.lon)));
        graticule(degreeRange(lon0, lon1, step), degreeRange(lat0, lat1, step), [lon0, lon1], [lat0, lat1], G.dense).forEach((ln) => {
          const lat = [], lon = [];
          let any = false;
          ln.plat.forEach((pla, i) => {
            const plo = ln.plon[i];
            let bj = -1, bd = Infinity;
            pl.forEach((p, j) => { const d = (plo - p.ptol_lon) ** 2 + (pla - p.ptol_lat) ** 2; if (d < bd) { bd = d; bj = j; } });
            const [la, lo] = this.mapPoint(m, pla, plo, rid, pl[bj].province);
            const keep = distToHull(laeaForward(c0[0], c0[1], la, lo), hull) <= G.hullKm;
            any = any || keep;
            lat.push(keep ? la : NaN); lon.push(keep ? lo : NaN);
          });
          if (any) out.push({ kind: ln.kind, value: ln.value, region: rid, lat, lon });
        });
      });
      return out;
    },
  };
  Object.assign(Calculator.prototype, CandidateTools);
  Object.assign(Calculator.prototype, GridTools);
  Object.assign(EmpireCalculator.prototype, GridTools);
  Object.assign(EmpireCalculator.prototype, CandidateTools);

  return { Calculator, EmpireCalculator, CandidateCatalogue, parseAngle, toKm, fromKm, haversineKm, laeaForward, laeaInverse,
    ptolemyText, smallestLevel, buildPrompt, promptLinks, PROMPT_URL_MAX, CENTER, LON_SCALE, GRID, gridSegments };
});
