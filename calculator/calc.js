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

  // ------------------------------------------------------------------ method ellipses
  // Every circle method has a global-Sigma ellipse (src/method_ellipse.py): the covariance of its
  // leave-one-out residuals scaled to the 68 % and 95 % conformal regions (q68, q95 sigma); one per
  // region in the Empire.
  const isNum = (x) => typeof x === "number" && !Number.isNaN(x);
  function methodEllipse(m, region) {
    const e = m && m.ellipse;
    if (!e) return null;
    if (e.regions) return region !== undefined && region !== null ? e.regions[String(region)] || null : null;
    return e;
  }
  const NO_ELLIPSE = { a_km: NaN, b_km: NaN, azimuth_deg: NaN, q68: NaN, q95: NaN, sigma: null };
  function ellipseFields(e) {
    if (!e) return Object.assign({}, NO_ELLIPSE);
    const s = e.sigma;
    return { a_km: e.a_km, b_km: e.b_km, azimuth_deg: e.azimuth_deg, q68: e.q68, q95: e.q95, sigma: [s[0][0], s[0][1], s[1][1]] };
  }
  /** Mahalanobis distance of a site from a prediction under a method ellipse (residual at the site's latitude). */
  function ellipseScore(e, lat, lon, plat, plon) {
    if (!e) return { d_sigma: NaN, in68: false, in95: false };
    const s = e.sigma, KX = 111.32, KY = 110.57;
    const r = [(lon - plon) * KX * Math.cos((lat * Math.PI) / 180), (lat - plat) * KY];
    const det = s[0][0] * s[1][1] - s[0][1] * s[0][1];
    const d = Math.sqrt((s[1][1] * r[0] * r[0] - 2 * s[0][1] * r[0] * r[1] + s[0][0] * r[1] * r[1]) / det);
    return { d_sigma: d, in68: d <= e.q68, in95: d <= e.q95 };
  }
  /** Leave-one-out coverage [68 %, 95 %] of a method's conformal regions (Empire: pooled over regions). */
  function ellipseCoverage(m) {
    const e = m && m.ellipse;
    if (!e) return [null, null];
    const recs = e.regions ? Object.values(e.regions) : [e];
    const n = recs.reduce((t, x) => t + x.n, 0);
    return [recs.reduce((t, x) => t + x.cov_68 * x.n, 0) / n, recs.reduce((t, x) => t + x.cov_95 * x.n, 0) / n];
  }
  /** Ring [lat, lon] of the k-sigma ellipse ([ee, en, nn] km^2) around a prediction (as PaperModel.ring). */
  function ellipseRing(pred, k, m) {
    const n = m || 72, [a, b, az] = ellipseAxes(pred.sigma), t0 = (az * Math.PI) / 180, out = [];
    for (let i = 0; i <= n; i++) {
      const t = (2 * Math.PI * i) / n, u = k * a * Math.cos(t), v = k * b * Math.sin(t);
      const e = u * Math.sin(t0) + v * Math.cos(t0), no = u * Math.cos(t0) - v * Math.sin(t0);
      out.push([pred.lat + no / 110.57, pred.lon + e / (111.32 * Math.cos((pred.lat * Math.PI) / 180))]);
    }
    return out;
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
        this.radii(m, ptolLat, ptolLon, opts), ellipseFields(methodEllipse(m)));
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
        Calculator.prototype.radii.call(this, m, ptolLat, ptolLon, opts), ellipseFields(methodEllipse(m, a.region)));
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
          ...ellipseScore(methodEllipse(m, e.region), lat, lon, r.la, r.lo),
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
    const paper = ctx.paper;
    add("3. Model positions are statistical estimates with the uncertainty given (the 68 % conformal region, which should contain about 68 % of real sites, and the 95 % conformal region, about 95 %). Say explicitly how uncertain each statement is.");
    add("4. A candidate is a hypothesis, not an identification: being inside a region means 'compatible with Ptolemy's coordinates', nothing more. Many unidentified entries can be compatible with the same site.");
    add("5. End with a short list of what the researcher should verify (e.g. the Pleiades pages, the catalogue entry and both recensions, epigraphy, archaeology of the site).");
    add("");
    add("## The model");
    if (paper) {
      add(`Area: ${ctx.area}. Correction: the method of the paper, a polynomial map of Ptolemy's coordinates fitted on ${ctx.n_known} places whose real site is known. The uncertainty is the covariance of the residuals of the ${paper.k_local} known places whose predictions are nearest (shrunk towards the global covariance), scaled to a 68 % and a 95 % conformal region (radii in sigma units). Errors and coverage below are leave-one-out (each place left out of the fit).`);
      add(paper.validated ? "Validation: this is the fit validated in the paper (98 curated cities of Hispania)."
        : "Validation: the paper validated the method only on the 98 curated cities of Hispania; on this area it is an extension, to be used as indicative.");
      if (paper.kriging) add("Kriging: the order-1 position is corrected with the residuals of nearby known places (GLS map plus simple kriging of its residuals).");
      ctx.methods.forEach((m) => add(`- ${m.label}: mean error ${fixed(m.mae_km, 1)} km (spatial blocks ${fixed(m.block_mae_km, 1)} km); the 68 % region covers ${pct(m.cov68)}, the 95 % region ${pct(m.cov95)}.`));
    } else {
      add(`Area: ${ctx.area}. Correction: affine maps fitted on ${ctx.n_known} places whose real site is known; an optional terrain prior moves an estimate towards low, flat land. The uncertainty is the covariance ellipse of each method's leave-one-out errors (one per region in the Empire), scaled to a 68 % and a 95 % conformal region (radii in sigma units). Errors and coverage below are leave-one-out (each place left out of the fit).`);
      ctx.methods.forEach((m) => add(`- ${m.label}: mean error ${fixed(m.mae_km, 1)} km; the 68 % region covers ${pct(m.cov68)}, the 95 % region ${pct(m.cov95)}.`));
      add(`Terrain prior applied: ${ctx.prior_on ? "yes" : "no"}.`);
    }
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
      fw.results.forEach((r) => add(isNum(r.a_km)
        ? `- ${r.label}: latitude ${fixed(r.lat, 4)}, longitude ${fixed(r.lon, 4)}; 68 % region ${fixed(r.q68, 2)} sigma (${fixed(r.q68 * r.a_km, 0)} x ${fixed(r.q68 * r.b_km, 0)} km, major axis ${fixed(r.azimuth_deg, 0)} degrees from north), 95 % region ${fixed(r.q95, 2)} sigma (${fixed(r.q95 * r.a_km, 0)} x ${fixed(r.q95 * r.b_km, 0)} km); nearest known site ${siteText(r.nearest)}.`
        : `- ${r.label}: latitude ${fixed(r.lat, 4)}, longitude ${fixed(r.lon, 4)}; nearest known site ${siteText(r.nearest)}.`));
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
        if (paper) add("Each catalogue entry was converted with the method; entries are ranked by the Mahalanobis distance d of the site from the entry's predicted position under its zone covariance (in sigma units). P = exp(-d^2/2) is 1 at the prediction, about 0.3 on the boundary of the 68 % region and 0.011 at 3 sigma; 'its 68 % / 95 % region' = the entry's conformal regions.");
        else add("Each catalogue entry was converted with the method; entries are ranked by distance to the site divided by the entry's own error scale. d = Mahalanobis distance of the site from the entry's predicted position under the method's covariance ellipse (in sigma units); 'its 68 % / 95 % region' = the method's conformal regions.");
        cand.rows.forEach((r) => {
          const ident = r.identified ? `identified as ${r.identification}` + (r.pleiades_url ? ` <${r.pleiades_url}>` : "") : "not identified";
          if (paper) {
            add(`${r.rank}. ${r.name} [${r.catalogue_id}, ${r.province}, ${r.feature_type.replace(/_/g, " ")}]: Ptolemy ${r.ptol_lon_text} / ${r.ptol_lat_text} (${r.recension}); predicted at ${fixed(r.pred_lat, 4)}, ${fixed(r.pred_lon, 4)}; ${fixed(r.distance_km, 0)} km from the site, d = ${fixed(r.d_sigma, 2)} sigma, P = ${fixed(r.P, 3)}, ${regionsText(r)}; ${ident}.`);
            return;
          }
          add(`${r.rank}. ${r.name} [${r.catalogue_id}, ${r.province}, ${r.feature_type.replace(/_/g, " ")}]: Ptolemy ${r.ptol_lon_text} / ${r.ptol_lat_text} (${r.recension}); predicted at ${fixed(r.pred_lat, 4)}, ${fixed(r.pred_lon, 4)}; ${fixed(r.distance_km, 0)} km from the site, d = ${fixed(r.d_sigma, 2)} sigma, ${regionsText(r)}; ${ident}.`);
        });
      }
      const inv = md.inverse;
      if (inv && inv.length) {
        add("");
        add("## Result 3: literal inverse (where Ptolemy would have put the modern position)");
        add(paper ? "Map of the paper solved for Ptolemy's coordinates; the range is the 95 % region carried back through the map (approximate)."
          : "Affine map solved for Ptolemy's coordinates, without the terrain prior; the range is the 95 % region (as a circle of the same area) carried back through the map (approximate).");
        inv.forEach((r) => add(`- ${r.label} (${r.where}): longitude ${fixed(r.ptol_lon, 2)} (${ptolemyText(r.ptol_lon)}) +/- ${fixed(r.pm_lon, 2)}, latitude ${fixed(r.ptol_lat, 2)} (${ptolemyText(r.ptol_lat)}) +/- ${fixed(r.pm_lat, 2)} degrees.`));
      }
    }
    add("");
    add("## Sources");
    add("- Ptolemaic coordinates and catalogue numbers (book.chapter.section.entry): Grasshoff, G. & Defaux, O. (2019), Catalog of Ptolemy's Geography, main books, Zenodo, doi:10.5281/zenodo.3585758.");
    add("- Identifications: Hotham, T. (2026), Ptolemy's world, measured, https://github.com/Tristan-Hotham/ptolemy (doi:10.5281/zenodo.23882603); Pleiades gazetteer, https://pleiades.stoa.org (links above).");
    add("- Model and calculator: Romera, J.M., Alvarez, I., Picon, A. (2026), Assessing the positional uncertainty of Ptolemy's Hispania: calibrated error ellipses, arXiv:2612.16494, https://doi.org/10.48550/arXiv.2612.16494; software: https://github.com/samtzai/roman_cities.");
    add("");
    add("## Question");
    add(ctx.question || defaultQuestion(ctx));
    return L.join("\n");
  }
  /** 'inside its 68 % region' / 'outside its 68 % region, inside its 95 % region' / ... (as src/candidates.py). */
  function regionsText(r) {
    if (r.in68) return "inside its 68 % region";
    if (r.in95) return "outside its 68 % region, inside its 95 % region";
    return "outside its 95 % region";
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
      pred_lon: r.pred_lon, distance_km: r.distance_km, d_sigma: r.d_sigma, in68: !!r.in68, in95: !!r.in95,
      identified: r.identified, identification: r.identification, pleiades_url: r.pleiades_url,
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
        const e = methodEllipse(m, a.region), r95 = e ? e.q95 * Math.sqrt(e.a_km * e.b_km) : NaN;
        return Object.assign(rec, { ptol_lon: plon, ptol_lat: plat, radius_95: r95, ptol_lon_text: ptolemyText(plon), ptol_lat_text: ptolemyText(plat) },
          ellipse(inv2(P), r95 * sx, r95 * sy));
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
            cov68: ellipseCoverage(this.methods[id])[0], cov95: ellipseCoverage(this.methods[id])[1] }; }),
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
          fw.results.push({ label: this.methodLabel(r.id), lat: r.lat, lon: r.lon, a_km: r.a_km, b_km: r.b_km, azimuth_deg: r.azimuth_deg,
            q68: r.q68, q95: r.q95, nearest: { name: near.name, km: near.km, pleiades: near.pleiades } });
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
  // ------------------------------------------------------------------ the paper method
  // Mirrors src/paper_calculator.py (tests/test_paper_calculator.py runs calculator/check_paper.js).
  // Order-1 affine map of the JCH paper (orders 2-3 as a comparison), zone-wise covariance (the 25
  // leave-one-out residual vectors whose predictions are nearest, shrunk towards the global one),
  // 68 % and 95 % conformal regions (q68, q95 sigma) and the score P = exp(-d^2/2).
  const KM_LAT = 110.57, KM_LON_EQ = 111.32;
  const PAPER_IDS = ["paper1", "paper2", "paper3"];
  const isPaperId = (id) => typeof id === "string" && /^paper[123]$/.test(id);
  const paperDegree = (id) => Number(id.slice(5));

  function paperTerms(plon, plat, degree, centre) {
    const x = plon - centre[0], y = plat - centre[1], out = [1];
    for (let d = 1; d <= degree; d++) for (let j = 0; j <= d; j++) out.push(x ** (d - j) * y ** j);
    return out;
  }
  const eastNorth = (dlat, dlon, lat) => [dlon * KM_LON_EQ * Math.cos(lat * DEG), dlat * KM_LAT];
  /** (major, minor) 1-sigma semi-axes and the major-axis azimuth (deg from north, 0-180) of [ee, en, nn]. */
  function ellipseAxes(s) {
    const [a, c, d] = s, m = (a + d) / 2, h = Math.sqrt(((a - d) / 2) ** 2 + c * c);
    const l1 = m + h, l2 = m - h;
    let ve = c, vn = l1 - a;
    if (Math.abs(ve) + Math.abs(vn) < 1e-12) { ve = l1 - d; vn = c; }
    if (Math.abs(ve) + Math.abs(vn) < 1e-12) { ve = a >= d ? 1 : 0; vn = a >= d ? 0 : 1; }
    const az = ((((Math.atan2(ve, vn) / DEG) % 180) + 180) % 180);
    return [Math.sqrt(Math.max(l1, 0)), Math.sqrt(Math.max(l2, 0)), az];
  }
  function mahal2(r, s) {
    const det = s[0] * s[2] - s[1] * s[1];
    return Math.sqrt((s[2] * r[0] * r[0] - 2 * s[1] * r[0] * r[1] + s[0] * r[1] * r[1]) / det);
  }
  /** Solves a small dense system a x = b (Gaussian elimination with partial pivoting). */
  function solveN(a, b) {
    const n = a.length, m = a.map((row, i) => row.concat([b[i]]));
    for (let c = 0; c < n; c++) {
      let p = c;
      for (let r = c + 1; r < n; r++) if (Math.abs(m[r][c]) > Math.abs(m[p][c])) p = r;
      [m[c], m[p]] = [m[p], m[c]];
      for (let r = c + 1; r < n; r++) {
        const f = m[r][c] / m[c][c];
        for (let k = c; k <= n; k++) m[r][k] -= f * m[c][k];
      }
    }
    const x = new Array(n).fill(0);
    for (let r = n - 1; r >= 0; r--) {
      let s = m[r][n];
      for (let k = r + 1; k < n; k++) s -= m[r][k] * x[k];
      x[r] = s / m[r][r];
    }
    return x;
  }
  /** Least squares coefficients (p x 2: columns lat, lon) of rows x -> [lat, lon] (normal equations). */
  function lstsq2(xs, ys) {
    const p = xs[0].length, a = [], b0 = new Array(p).fill(0), b1 = new Array(p).fill(0);
    for (let i = 0; i < p; i++) a.push(new Array(p).fill(0));
    xs.forEach((x, r) => {
      for (let i = 0; i < p; i++) {
        b0[i] += x[i] * ys[r][0]; b1[i] += x[i] * ys[r][1];
        for (let j = 0; j < p; j++) a[i][j] += x[i] * x[j];
      }
    });
    const c0 = solveN(a, b0), c1 = solveN(a, b1);
    return c0.map((v, i) => [v, c1[i]]);
  }
  const applyCoef = (x, c) => [0, 1].map((j) => x.reduce((s, v, i) => s + v * c[i][j], 0));
  function conformalQuantile(scores, level) {
    const s = scores.slice().sort((a, b) => a - b), k = Math.ceil((s.length + 1) * level);
    return s[Math.min(k, s.length) - 1];
  }

  /** One area of paper_models.json (Hispania 98 / 241, or one region of the Empire). */
  class PaperModel {
    constructor(rec, method, places) {
      this.rec = rec; this.frame = rec.frame; this.centre = rec.centre;
      this.k = method.k_local; this.kappa = method.kappa; this.level = method.conformal_level;
      this.innerLevel = method.inner_level === undefined ? 0.68 : method.inner_level;
      this.models = {};
      Object.entries(rec.models).forEach(([d, m]) => (this.models[Number(d)] = m));
      this.kr = rec.kriging || null;
      // the known places of this area (models.json order), for the validation and the grid
      this.places = places ? rec.place_index.map((i) => places[i]) : null;
    }
    km(lat, lon) {
      return this.frame.kind === "utm30" ? toKm(lat, lon) : laeaForward(this.frame.lat0, this.frame.lon0, lat, lon);
    }
    /** Ptolemy terms centred as in src/paper/core.py (centre (10, 40) in Hispania). */
    terms(plon, plat, degree) { return paperTerms(plon - this.centre[0] + 10, plat - this.centre[1] + 40, degree, [10, 40]); }
    /** Shrunk local sigma [ee, en, nn] (km^2) at a point (km) from a residual pool. */
    sigmaAtKm(degree, xy, pool) {
      const m = pool || this.models[degree], pxy = m.pxy, r = m.resid, sg = m.s_global;
      const order = pxy.map((p, i) => [Math.hypot(p[0] - xy[0], p[1] - xy[1]), i]);
      order.sort((a, b) => a[0] - b[0] || a[1] - b[1]);
      let ee = 0, en = 0, nn = 0;
      const k = Math.min(this.k, order.length);
      for (let j = 0; j < k; j++) { const v = r[order[j][1]]; ee += v[0] * v[0]; en += v[0] * v[1]; nn += v[1] * v[1]; }
      const w = k + this.kappa;
      return [(ee + this.kappa * sg[0][0]) / w, (en + this.kappa * sg[0][1]) / w, (nn + this.kappa * sg[1][1]) / w];
    }
    sigmaAt(degree, lat, lon) { return this.sigmaAtKm(degree, this.km(lat, lon)); }
    /** Modern (lat, lon) of a Ptolemy point: the map (and, for order 1, optionally the kriged residual). */
    mapPoint(degree, plat, plon, kriging) {
      const x = this.terms(plon, plat, degree);
      let p = applyCoef(x, this.models[degree].coef);
      if (kriging && degree === 1 && this.kr) {
        const loc = this.km(p[0], p[1]), kr = this.kr;
        p = applyCoef(x, kr.b);
        kr.xy.forEach((q, j) => {
          const c = kr.partial_sill_km2 * Math.exp(-Math.hypot(loc[0] - q[0], loc[1] - q[1]) / kr.range_km);
          p[0] += c * kr.alpha[j][0]; p[1] += c * kr.alpha[j][1];
        });
      }
      return p;
    }
    /** {lat, lon, sigma, a_km, b_km, azimuth_deg, q68, q95} of a Ptolemy point. */
    predict(degree, plat, plon, kriging) {
      const [lat, lon] = this.mapPoint(degree, plat, plon, kriging);
      const sigma = this.sigmaAt(degree, lat, lon), [a, b, az] = ellipseAxes(sigma);
      const m = this.models[degree];
      return { lat, lon, sigma, a_km: a, b_km: b, azimuth_deg: az, q68: m.q68, q95: m.q95 };
    }
    /** Mahalanobis distance d of a site to a prediction, P = exp(-d^2/2) and inside the 68 % / 95 % regions. */
    score(pred, lat, lon, degree) {
      const r = eastNorth(lat - pred.lat, lon - pred.lon, lat), d = mahal2(r, pred.sigma), m = this.models[degree];
      return { d, P: Math.exp(-0.5 * d * d), inside_68: d <= m.q68, inside_95: d <= m.q95, dist_km: haversineKm(pred.lat, pred.lon, lat, lon) };
    }
    /** Ring [lat, lon] of the k-sigma ellipse around a prediction (as src/figures ellipse_ring). */
    ring(pred, k, m) {
      const n = m || 72, [a, b, az] = ellipseAxes(pred.sigma), t0 = az * DEG, out = [];
      for (let i = 0; i <= n; i++) {
        const t = (2 * Math.PI * i) / n, u = k * a * Math.cos(t), v = k * b * Math.sin(t);
        const e = u * Math.sin(t0) + v * Math.cos(t0), no = u * Math.cos(t0) - v * Math.sin(t0);
        out.push([pred.lat + no / KM_LAT, pred.lon + e / (KM_LON_EQ * Math.cos(pred.lat * DEG))]);
      }
      return out;
    }
    /** Literal inverse: Ptolemy (lon, lat) of a modern point (Newton on the map) and its 95 % region in degrees. */
    inverse(degree, lat, lon) {
      const c1 = this.models[1].coef, c = this.models[degree].coef;
      // start: the inverse of the order-1 map
      const P = [[c1[1][1], c1[2][1]], [c1[1][0], c1[2][0]]];
      let v = solve2(P, [lon - c1[0][1], lat - c1[0][0]]);
      let plon = v[0] + this.centre[0], plat = v[1] + this.centre[1];
      const f = (lo, la) => applyCoef(this.terms(lo, la, degree), c);
      let J = null;
      const err = (lo, la) => { const q = f(lo, la); return Math.hypot(q[1] - lon, q[0] - lat); };
      // damped Newton: halve the step while it does not reduce the misfit (orders 2-3 can fold)
      for (let it = 0; it < 100; it++) {
        const p0 = f(plon, plat), h = 1e-6;
        const pl = f(plon + h, plat), pa = f(plon, plat + h);
        J = [[(pl[1] - p0[1]) / h, (pa[1] - p0[1]) / h], [(pl[0] - p0[0]) / h, (pa[0] - p0[0]) / h]]; // d(lon, lat)/d(plon, plat)
        const step = solve2(J, [lon - p0[1], lat - p0[0]]), e0 = err(plon, plat);
        let t = 1;
        while (t > 1e-6 && !(err(plon + t * step[0], plat + t * step[1]) < e0)) t /= 2;
        if (t <= 1e-6) break;
        plon += t * step[0]; plat += t * step[1];
        if (Math.abs(t * step[0]) + Math.abs(t * step[1]) < 1e-12) break;
      }
      const converged = err(plon, plat) < 1e-7;
      const s = this.sigmaAt(degree, lat, lon), q = this.models[degree].q95;
      const sx = 1 / (KM_LON_EQ * Math.cos(lat * DEG)), sy = 1 / KM_LAT;
      // 95 % region in modern degrees, then through the inverse Jacobian
      const cm = [[q * q * s[0] * sx * sx, q * q * s[1] * sx * sy], [q * q * s[1] * sx * sy, q * q * s[2] * sy * sy]];
      const Ji = inv2(J);
      const t = [[0, 0], [0, 0]];
      for (let i = 0; i < 2; i++) for (let j = 0; j < 2; j++) for (let k = 0; k < 2; k++) for (let l = 0; l < 2; l++) t[i][j] += Ji[i][k] * cm[k][l] * Ji[j][l];
      const tr = t[0][0] + t[1][1], det = t[0][0] * t[1][1] - t[0][1] ** 2, disc = Math.sqrt(Math.max((tr * tr) / 4 - det, 0));
      return { ptol_lon: plon, ptol_lat: plat, pm_lon: Math.sqrt(t[0][0]), pm_lat: Math.sqrt(t[1][1]),
        semi_major: Math.sqrt(tr / 2 + disc), semi_minor: Math.sqrt(Math.max(tr / 2 - disc, 0)),
        angle: (0.5 * Math.atan2(2 * t[0][1], t[0][0] - t[1][1])) / DEG, sigma: s, q95: q, converged };
    }
    /**
     * Recomputes the validation of the paper from the known places (needs `places`): leave-one-out
     * errors, 1-sigma coverage with the training covariance (normality check), the conformal radii
     * q68 / q95 and (nested) the out-of-sample coverage of the 68 % and 95 % regions; full-fit
     * coefficients and 1-sigma axes.
     */
    validate(degree, nested) {
      const P = this.places, n = P.length, g = this.rec.groups;
      const xs = P.map((p) => this.terms(p.ptol_lon, p.ptol_lat, degree)), ys = P.map((p) => [p.lat, p.lon]), pdim = xs[0].length;
      const fitOn = (idx) => lstsq2(idx.map((i) => xs[i]), idx.map((i) => ys[i]));
      const res = (i, c) => { const q = applyCoef(xs[i], c); return [eastNorth(ys[i][0] - q[0], ys[i][1] - q[1], ys[i][0]), q]; };
      const all = [...Array(n).keys()], coef = fitOn(all);
      const rin = all.map((i) => res(i, coef)[0]);
      const cov = (rs, den) => { let a = 0, b = 0, c = 0; rs.forEach((r) => { a += r[0] * r[0]; b += r[0] * r[1]; c += r[1] * r[1]; }); return [a / den, b / den, c / den]; };
      const axes = ellipseAxes(cov(rin, n - pdim));
      const loo = (idx) => {
        const out = {};
        [...new Set(idx.map((i) => g[i]))].forEach((gr) => {
          const tr = idx.filter((i) => g[i] !== gr), c = fitOn(tr);
          idx.filter((i) => g[i] === gr).forEach((i) => { out[i] = res(i, c); });
        });
        return out;
      };
      const L0 = loo(all);
      let err = 0, in1 = 0;
      [...new Set(g)].forEach((gr) => {
        const tr = all.filter((i) => g[i] !== gr), c = fitOn(tr);
        const s = cov(tr.map((i) => res(i, c)[0]), tr.length - pdim);
        all.filter((i) => g[i] === gr).forEach((i) => { const [r] = res(i, c); if (mahal2(r, s) <= 1) in1 += 1; });
      });
      all.forEach((i) => { err += haversineKm(L0[i][1][0], L0[i][1][1], ys[i][0], ys[i][1]); });
      const pool = (idx, Lx) => ({ resid: idx.map((i) => Lx[i][0]), pxy: idx.map((i) => this.km(Lx[i][1][0], Lx[i][1][1])),
        s_global: (() => { const s = cov(idx.map((i) => Lx[i][0]), idx.length); return [[s[0], s[1]], [s[1], s[2]]]; })() });
      const calScores = (idx, Lx, own) => {
        const pl = pool(idx, Lx);
        return idx.map((i, j) => {
          const keep = idx.map((_, jj) => jj).filter((jj) => g[idx[jj]] !== g[i]);
          const sub = { resid: keep.map((jj) => pl.resid[jj]), pxy: keep.map((jj) => pl.pxy[jj]),
            s_global: own ? (() => { const s = cov(keep.map((jj) => pl.resid[jj]), keep.length); return [[s[0], s[1]], [s[1], s[2]]]; })() : pl.s_global };
          return mahal2(pl.resid[j], this.sigmaAtKm(degree, pl.pxy[j], sub));
        });
      };
      const cal0 = calScores(all, L0, false);
      const q68 = conformalQuantile(cal0, this.innerLevel), q95 = conformalQuantile(cal0, this.level);
      const out = { coef, loo_mae_km: err / n, cov_1sigma: in1 / n, q68, q95, axes_km: axes };
      if (nested) {
        let in68 = 0, in95 = 0;
        [...new Set(g)].forEach((gr) => {
          const tr = all.filter((i) => g[i] !== gr), Lx = loo(tr), cal = calScores(tr, Lx, true);
          const qa = conformalQuantile(cal, this.innerLevel), qb = conformalQuantile(cal, this.level);
          const c = fitOn(tr), pl = pool(tr, Lx);
          all.filter((i) => g[i] === gr).forEach((i) => {
            const [r, pr] = res(i, c), d = mahal2(r, this.sigmaAtKm(degree, this.km(pr[0], pr[1]), pl));
            if (d <= qa) in68 += 1;
            if (d <= qb) in95 += 1;
          });
        });
        out.cov_68 = in68 / n;
        out.cov_95 = in95 / n;
      }
      return out;
    }
  }

  /**
   * The paper method on a calculator: areas of paper_models.json (Hispania: one area; Empire:
   * one per region) and the predictions of every catalogue entry for the finder.
   */
  const PaperTools = {
    attachPaper(bundle, areaKey) {
      this.paperBundle = bundle;
      this.paperArea = areaKey || null;
      this.paperAreas = {};
      Object.entries(bundle.areas).forEach(([k, rec]) => {
        if (!this.isEmpire() && k !== areaKey) return;
        this.paperAreas[k] = new PaperModel(rec, bundle.method, this.places);
      });
      this.paperCache = {};
      return this;
    },
    hasPaper() { return !!this.paperBundle; },
    /** Area (PaperModel) for a region id (Empire) or the Hispania area. */
    paperModel(region) { return this.isEmpire() ? this.paperAreas[region] || null : this.paperAreas[this.paperArea]; },
    paperLabel(id) {
      const d = paperDegree(id);
      return d === 1 ? "Paper method: order-1 affine map" : `Order-${d} polynomial (comparison, not recommended)`;
    },
    /** Paper prediction for the UI and the prompt (same keys as predict(), plus the ellipse). opts: {region, province, kriging}. */
    paperPredict(id, ptolLat, ptolLon, opts) {
      opts = opts || {};
      const degree = paperDegree(id), out = { id, paper: true, degree, kriging: !!(opts.kriging && degree === 1), has_prior: false };
      if (this.isEmpire()) {
        const a = this.assign(ptolLat, ptolLon, opts);
        Object.assign(out, { region: a.region, province: a.province, modelled: a.modelled && !!this.paperAreas[a.region], why: a.why });
        if (!out.modelled) return out;
      } else out.province = opts.province || this.assignProvince(ptolLat, ptolLon, opts.excludeIndex);
      const pm = this.paperModel(out.region);
      const p = pm.predict(degree, ptolLat, ptolLon, out.kriging);
      return Object.assign(out, p, { lat_noprior: p.lat, lon_noprior: p.lon, radius_90: p.q95 * Math.sqrt(p.a_km * p.b_km), radius_80: null,
        confidence_level: "-", modelled: true });
    },
    /** Predictions of every catalogue entry (cached): [{lat, lon, sigma, ...} or null]. */
    paperEntryPredictions(id, kriging) {
      const key = id + (kriging ? "k" : "");
      if (this.paperCache[key]) return this.paperCache[key];
      const degree = paperDegree(id), kr = !!(kriging && degree === 1);
      const out = this.catalogue.entries.map((e) => {
        const pm = this.isEmpire() ? this.paperAreas[e.region] : this.paperModel();
        return pm ? pm.predict(degree, e.ptol_lat, e.ptol_lon, kr) : null;
      });
      this.paperCache[key] = out;
      return out;
    },
    /** Finder with the paper score: entries ranked by the Mahalanobis distance d (P = exp(-d^2/2)). */
    paperFind(lat, lon, id, n, types, kriging) {
      const degree = paperDegree(id), preds = this.paperEntryPredictions(id, kriging), rows = [];
      this.catalogue.entries.forEach((e, i) => {
        if ((types || "sites") === "sites" && !SITE_TYPES.includes(e.feature_type)) return;
        const p = preds[i];
        if (!p) return;
        const pm = this.isEmpire() ? this.paperAreas[e.region] : this.paperModel();
        rows.push({ i, p, s: pm.score(p, lat, lon, degree) });
      });
      rows.sort((a, b) => a.s.d - b.s.d || a.i - b.i);
      return rows.slice(0, n === undefined ? 10 : n).map((r, k) => Object.assign({ rank: k + 1, index: r.i }, this.catalogue.entries[r.i], {
        pred_lat: r.p.lat, pred_lon: r.p.lon, distance_km: r.s.dist_km, d_sigma: r.s.d, P: r.s.P, in68: r.s.inside_68, in95: r.s.inside_95,
        a_km: r.p.a_km, b_km: r.p.b_km, azimuth_deg: r.p.azimuth_deg, q68: r.p.q68, q95: r.p.q95, sigma: r.p.sigma, paper: true,
        ptol_lon_text: ptolemyText(this.catalogue.entries[r.i].ptol_lon), ptol_lat_text: ptolemyText(this.catalogue.entries[r.i].ptol_lat),
        pleiades_url: pleiadesUrl(this.catalogue.entries[r.i].pleiades),
      }));
    },
    /** Literal inverse with the paper map (Newton for orders 2-3). */
    paperInverse(lat, lon, id, a) {
      const rec = { method: id, region: a.region, province: a.province, modelled: !!a.modelled, paper: true };
      const pm = this.paperModel(a.region);
      if (!a.modelled || !pm) return Object.assign(rec, { modelled: false });
      const r = pm.inverse(paperDegree(id), lat, lon);
      // a fold of an order-2/3 map: no single Ptolemy position maps here
      if (!r.converged) return Object.assign(rec, { modelled: false, why: "not_invertible" });
      return Object.assign(rec, r, { ptol_lon_text: ptolemyText(r.ptol_lon), ptol_lat_text: ptolemyText(r.ptol_lat) });
    },
    /** Zones of Ptolemy's grid (every second node) of the area(s): [{lat, lon, sigma, q68, q95, ...}]. */
    paperZones(id) {
      const degree = paperDegree(id), out = [];
      Object.entries(this.paperAreas).forEach(([k, pm]) => {
        const m = pm.models[degree];
        if (!m) return;
        m.zones.forEach((z) => out.push(Object.assign({ area: k, sigma: z.s, q68: m.q68, q95: m.q95 }, z)));
      });
      return out;
    },
    /** Paper metrics of the method (headline numbers shown in the UI and the prompt). */
    paperMetrics(id, region) {
      const pm = this.paperModel(region) || Object.values(this.paperAreas)[0];
      const d = paperDegree(id), m = pm.models[d].metrics, paper = pm.rec.paper && pm.rec.paper[String(d)];
      return Object.assign({}, m, paper ? { paper } : {}, { validated: !!pm.rec.validated });
    },
    /** Ptolemy's graticule drawn with the paper map (clipped as the other methods). */
    paperGrid(id, step) {
      const degree = paperDegree(id), G = GRID, out = [];
      if (!this.isEmpire()) {
        const pm = this.paperModel(), r = this.models.raster, g = this.grid;
        const isLand = (la, lo) => {
          if (!g) return true;
          const row = Math.floor((r.lat_max - la) / r.d_lat), col = Math.floor((lo - r.lon_min) / r.d_lon);
          return row >= 0 && row < r.nrows && col >= 0 && col < r.ncols && g[row * r.ncols + col] > 0;
        };
        graticule(degreeRange(G.hispaniaLons[0], G.hispaniaLons[1], step), degreeRange(G.hispaniaLats[0], G.hispaniaLats[1], step),
          G.lonSpan, G.latSpan, G.dense).forEach((ln) => {
          const lat = [], lon = [];
          let any = false;
          ln.plat.forEach((pla, i) => {
            const [la, lo] = pm.mapPoint(degree, pla, ln.plon[i], false);
            const keep = isLand(la, lo) && inPolygon(lo, la, G.iberia);
            any = any || keep; lat.push(keep ? la : NaN); lon.push(keep ? lo : NaN);
          });
          if (any) out.push({ kind: ln.kind, value: ln.value, province: "all", lat, lon });
        });
        return out;
      }
      Object.entries(this.paperAreas).forEach(([rid, pm]) => {
        const c0 = this.regions[rid].centre, pl = pm.places;
        const lon0 = Math.floor(Math.min(...pl.map((p) => p.ptol_lon))), lon1 = Math.ceil(Math.max(...pl.map((p) => p.ptol_lon)));
        const lat0 = Math.floor(Math.min(...pl.map((p) => p.ptol_lat))), lat1 = Math.ceil(Math.max(...pl.map((p) => p.ptol_lat)));
        const hull = convexHull(pl.map((p) => laeaForward(c0[0], c0[1], p.lat, p.lon)));
        graticule(degreeRange(lon0, lon1, step), degreeRange(lat0, lat1, step), [lon0, lon1], [lat0, lat1], G.dense).forEach((ln) => {
          const lat = [], lon = [];
          let any = false;
          ln.plat.forEach((pla, i) => {
            const [la, lo] = pm.mapPoint(degree, pla, ln.plon[i], false);
            const keep = distToHull(laeaForward(c0[0], c0[1], la, lo), hull) <= G.hullKm;
            any = any || keep; lat.push(keep ? la : NaN); lon.push(keep ? lo : NaN);
          });
          if (any) out.push({ kind: ln.kind, value: ln.value, region: rid, lat, lon });
        });
      });
      return out;
    },
    /** Context of the prompt for paper methods (passed to buildPrompt; same keys as src/paper_calculator.py). */
    paperPromptContext(q) {
      const ids = q.methods || ["paper1"], kriging = !!q.kriging;
      const area = this.isEmpire() ? "Roman Empire (13 regional maps of the Geography)" : this.paperModel().rec.label;
      const ctx = { area, n_known: this.isEmpire() ? this.places.length : this.paperModel().places.length, methods: [], prior_on: false,
        name: q.name || "", question: q.question || "", forward: null, modern: null, paper: null };
      const first = this.isEmpire() ? null : this.paperModel();
      ctx.paper = { validated: !!(first && first.rec.validated), kriging, q68_level: 68, q95_level: 95,
        k_local: this.paperBundle.method.k_local, kappa: this.paperBundle.method.kappa };
      ids.forEach((id) => {
        const m = this.paperMetrics(id), rec = { label: this.paperLabel(id) + (kriging && id === "paper1" ? " + kriging" : ""),
          mae_km: m.loo_mae_km, block_mae_km: m.block_mae_km, cov68: m.cov_68, cov95: m.cov_95, paper: true };
        if (kriging && id === "paper1") { const kr = (this.paperModel() || Object.values(this.paperAreas)[0]).kr.metrics; rec.mae_km = kr.loo_mae_km; }
        ctx.methods.push(rec);
      });
      if (q.ptolemy) {
        const [plon, plat] = q.ptolemy, opts = Object.assign({ kriging }, q.forwardOpts || {});
        const res = ids.map((id) => this.paperPredict(id, plat, plon, opts));
        const r0 = res[0];
        const fw = { ptol_lon: plon, ptol_lat: plat, province: r0.province,
          region_name: this.isEmpire() && this.regions[r0.region] ? this.regions[r0.region].name : null,
          how: q.how || "automatic: majority of the 5 nearest known places in Ptolemy's frame", not_modelled: null, results: [] };
        if (this.isEmpire() && !r0.modelled) fw.not_modelled = this.notModelledText(r0);
        else res.forEach((r) => {
          const near = this.nearestKnown(r.lat, r.lon, 1, q.skipKnown)[0];
          fw.results.push({ label: this.paperLabel(r.id) + (r.kriging ? " + kriging" : ""), lat: r.lat, lon: r.lon, a_km: r.a_km, b_km: r.b_km,
            azimuth_deg: r.azimuth_deg, q68: r.q68, q95: r.q95, nearest: { name: near.name, km: near.km, pleiades: near.pleiades }, paper: true });
        });
        ctx.forward = fw;
      }
      if (q.modern) {
        const [lat, lon] = q.modern, types = q.types || "sites", cm = q.candidateMethod || "paper1";
        const md = { lat, lon, not_modelled: null };
        md.nearest = this.nearestKnown(lat, lon, 3).map((s) => ({ name: s.name, km: s.km, pleiades: s.pleiades }));
        const a = this.assignModern(lat, lon);
        if (!a.modelled) md.not_modelled = this.notModelledText(a);
        else {
          const rows = this.paperFind(lat, lon, cm, q.n === undefined ? 10 : q.n, types, kriging);
          md.candidates = { label: this.paperLabel(cm), space: types === "sites" ? "settlements and ports" : "all point features", paper: true,
            rows: rows.map((r) => ({ rank: r.rank, catalogue_id: r.catalogue_id, name: r.name, province: r.province, feature_type: r.feature_type,
              ptol_lon_text: r.ptol_lon_text, ptol_lat_text: r.ptol_lat_text, recension: r.recension, pred_lat: r.pred_lat, pred_lon: r.pred_lon,
              distance_km: r.distance_km, d_sigma: r.d_sigma, P: r.P, in68: r.in68, in95: r.in95, identified: r.identified, identification: r.identification,
              pleiades_url: r.pleiades_url })) };
          const ia = this.inverseAssignment(lat, lon, q.inverseOpts);
          md.inverse = ids.map((id) => this.paperInverse(lat, lon, id, ia)).filter((r) => r.modelled).map((r) => ({ label: this.paperLabel(r.method),
            where: this.whereText(r.region, r.province), ptol_lon: r.ptol_lon, ptol_lat: r.ptol_lat, pm_lon: r.pm_lon, pm_lat: r.pm_lat }));
        }
        ctx.modern = md;
      }
      return ctx;
    },
  };
  Object.assign(Calculator.prototype, CandidateTools);
  Object.assign(Calculator.prototype, PaperTools);
  Object.assign(EmpireCalculator.prototype, PaperTools);
  Object.assign(Calculator.prototype, GridTools);
  Object.assign(EmpireCalculator.prototype, GridTools);
  Object.assign(EmpireCalculator.prototype, CandidateTools);

  return { Calculator, EmpireCalculator, CandidateCatalogue, parseAngle, toKm, fromKm, haversineKm, laeaForward, laeaInverse,
    ptolemyText, smallestLevel, buildPrompt, promptLinks, PROMPT_URL_MAX, CENTER, LON_SCALE, GRID, gridSegments,
    PaperModel, PAPER_IDS, isPaperId, ellipseAxes, methodEllipse, ellipseRing, ellipseScore, ellipseCoverage };
});
