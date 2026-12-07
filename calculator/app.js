/* Ptolemy calculator UI. Arithmetic lives in calc.js (same as src/calculator.py). */
(function () {
  "use strict";
  const COLORS = { paper1: "#b03a2e", paper2: "#8e44ad", paper3: "#b8860b", baseline: "#e67e22", reference: "#2a7ab0", best: "#1a9850" };
  const FALLBACK = ["#8e44ad", "#c0392b", "#16a085"];
  const $ = (id) => document.getElementById(id);
  const fmt = (x, d) => (x === null || x === undefined || Number.isNaN(x) ? "–" : x.toFixed(d));
  const esc = (s) => String(s).replace(/[&<>"]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" })[c]);
  const fmtLat = (x) => `${Math.abs(x).toFixed(3)}° ${x < 0 ? "S" : "N"}`;
  const fmtLon = (x) => `${Math.abs(x).toFixed(3)}° ${x < 0 ? "W" : "E"}`;

  let calc = null, map = null, layers = {}, layerControl = null;
  const state = { known: null, tab: "forward", last: null, modern: null };
  const gridCache = new Map();
  const TABS = ["forward", "finder", "inverse"];
  // Three data modes: the 98 curated cities of the JCH paper (validated), the 241 places of Hispania and
  // the Roman Empire (13 regions). The two Hispania modes share the bundle of models.json and differ by
  // the area of paper_models.json (src/paper_calculator.py) that the paper method uses.
  const KIND_FILES = {
    hispania: ["models.json", "prior_grid.bin", "candidates.json", "paper_models.json"],
    empire: ["empire/models.json", "empire/prior_grids.bin", "empire/candidates.json", "empire/paper_models.json"],
  };
  const MODES = {
    h98: { kind: "hispania", area: "h98", home: [40.0, -4.0, 6], n: 98, title: "Roman Hispania · 98 cities", data: null },
    h241: { kind: "hispania", area: "h241", home: [40.0, -4.0, 6], n: 241, title: "Roman Hispania · 241 places", data: null },
    empire: { kind: "empire", area: null, home: [38.0, 15.0, 4], n: 2187, title: "Roman Empire", data: null },
  };
  const kindData = {};
  let mode = "h98";
  const EMP_NAME = { global: "One map for the empire", region: "One map per region", province_pooled: "Per province, pooled" };
  const isEmpire = () => MODES[mode].kind === "empire";
  const isPaper = (id) => PtolemyCalc.isPaperId(id);
  // table headers are upper case: keep σ, d and P as written (an upper-case σ reads as a sum)
  const thCell = (h) => `<th>${/[σ²]/.test(h) ? `<span class="nc">${h}</span>` : h}</th>`;

  // Base maps. The two ancient-world maps are open data (CC BY 4.0) and may be used on public sites with attribution.
  const CC = '<a href="https://creativecommons.org/licenses/by/4.0/" target="_blank" rel="noopener">CC BY 4.0</a>';
  const BASEMAPS = [
    { name: "Roman Empire (DARE)", url: "https://dh.gu.se/tiles/imperium/{z}/{x}/{y}.png",
      opts: { minZoom: 3, maxNativeZoom: 11, maxZoom: 18,
        attribution: `Base map: <a href="https://dh.gu.se/dare/" target="_blank" rel="noopener">Digital Atlas of the Roman Empire</a> (DARE), J. Åhlfeldt, University of Gothenburg, ${CC}` } },
    { name: "Ancient world (CAWM / AWMC)", url: "https://cawm.lib.uiowa.edu/tiles/{z}/{x}/{y}.png",
      opts: { minZoom: 3, maxNativeZoom: 11, maxZoom: 18,
        attribution: `Base map: <a href="https://cawm.lib.uiowa.edu/" target="_blank" rel="noopener">Consortium of Ancient World Mappers</a> (successor of the AWMC tiles), ${CC}` } },
    { name: "OpenStreetMap (modern)", url: "https://tile.openstreetmap.org/{z}/{x}/{y}.png",
      opts: { maxZoom: 18, attribution: "&copy; OpenStreetMap contributors" } },
    { name: "Shaded relief (modern)", url: "https://server.arcgisonline.com/ArcGIS/rest/services/World_Shaded_Relief/MapServer/tile/{z}/{y}/{x}",
      opts: { maxZoom: 13, attribution: "Tiles &copy; Esri" } },
    { name: "OpenTopoMap (modern)", url: "https://{s}.tile.opentopomap.org/{z}/{x}/{y}.png",
      opts: { maxZoom: 17, attribution: "&copy; OpenTopoMap (CC-BY-SA)" } },
  ];

  const colorOf = (id, i) => COLORS[id] || FALLBACK[i % FALLBACK.length];
  const methodIndex = (id) => calc.models.methods.findIndex((m) => m.id === id);
  const colorFor = (id) => colorOf(id, isPaper(id) ? 0 : methodIndex(id));
  /** Short name of any method (paper method or one of the other models). */
  const methodName = (id) => (isPaper(id) ? calc.paperLabel(id) : shortLabel(calc.methods[id]));
  /** Paper metrics of a method in the current mode (Empire: averaged over the regions, weighted by places). */
  function paperMetrics(id) {
    const d = PtolemyCalc.isPaperId(id) ? Number(id.slice(-1)) : 1;
    if (!isEmpire()) return calc.paperModel().models[d].metrics;
    const out = {}, keys = ["loo_mae_km", "block_mae_km", "cov_1sigma", "cov_90"];
    let n = 0;
    Object.values(calc.paperAreas).forEach((pm) => {
      const m = pm.models[d].metrics, w = pm.rec.n;
      keys.forEach((k) => (out[k] = (out[k] || 0) + w * m[k])); n += w;
    });
    keys.forEach((k) => (out[k] /= n));
    return out;
  }
  /** Kriging metrics of the mode ({loo_mae_km, ols_loo_mae_km, ...}; Empire: weighted by places). */
  function krigingMetrics() {
    if (!isEmpire()) return calc.paperModel().kr.metrics;
    const out = { loo_mae_km: 0, ols_loo_mae_km: 0, cov_1sigma: 0, cov_90: 0 };
    let n = 0;
    Object.values(calc.paperAreas).forEach((pm) => {
      const w = pm.rec.n; Object.keys(out).forEach((k) => (out[k] += w * pm.kr.metrics[k])); n += w;
    });
    Object.keys(out).forEach((k) => (out[k] /= n));
    return out;
  }
  /** Known places of the mode (indices of models.json): the 98 in the validated mode. */
  const knownIndices = () => (mode === "h98" ? calc.paperModel().rec.place_index : calc.places.map((_, i) => i));
  const shortLabel = (m) => {
    if (isEmpire()) return (EMP_NAME[m.cell.model] || m.label) + (m.prior ? " + prior" : "");
    const t = m.label.replace(/ \+ terrain prior$/, ""); return t[0].toUpperCase() + t.slice(1);
  };
  const regionName = (id) => (calc.regions && calc.regions[id] ? calc.regions[id].name : id);
  const thousands = (n) => String(n).replace(/\B(?=(\d{3})+(?!\d))/g, "\u202f");
  // place names of the Hispania table are upper case: show them as ordinary names
  const nice = (s) => (s === s.toUpperCase() && /[A-Z]{3}/.test(s) ? s.toLowerCase().replace(/(^|[\s\-(])([a-zà-ÿ])/g, (m, a, b) => a + b.toUpperCase()) : s);
  const confLevel = () => Number($("confLevel").value) === 80 ? 80 : 90;
  const radiusOf = (r) => (confLevel() === 80 ? r.radius_80 : r.radius_90);

  function showMsg(text) { const el = $("msg"); el.textContent = text || ""; el.hidden = !text; }

  // ---------------------------------------------------------------- setup
  async function loadBundle(key) {
    const M = MODES[key];
    if (M.data) return M.data;
    if (!kindData[M.kind]) {
      const rs = await Promise.all(KIND_FILES[M.kind].map((f) => fetch(f)));
      if (!rs.every((r) => r.ok)) throw new Error("HTTP " + rs.map((r) => r.status).join("/"));
      const [models, grid, cands, paper] = [await rs[0].json(), new Uint8Array(await rs[1].arrayBuffer()), await rs[2].json(), await rs[3].json()];
      kindData[M.kind] = { models, grid, cands, paper };
    }
    const { models, grid, cands, paper } = kindData[M.kind];
    const c = M.kind === "empire" ? new PtolemyCalc.EmpireCalculator(models, grid) : new PtolemyCalc.Calculator(models, grid);
    c.setCatalogue(cands);
    c.attachPaper(paper, M.area);
    M.data = { models, calc: c, cands, paper };
    return M.data;
  }

  async function init() {
    buildMap();
    $("form").addEventListener("submit", (e) => { e.preventDefault(); run(); });
    $("clear").addEventListener("click", () => clearAll());
    $("known").addEventListener("change", onKnown);
    document.querySelectorAll("[data-copy]").forEach((b) => b.addEventListener("click", copyBib));
    document.querySelectorAll("[data-mode]").forEach((b) => b.addEventListener("click", () => switchMode(b.dataset.mode)));
    document.querySelectorAll("[data-tab]").forEach((b) => {
      b.addEventListener("click", () => setTab(b.dataset.tab));
      b.addEventListener("keydown", (e) => {
        const d = { ArrowRight: 1, ArrowLeft: -1 }[e.key];
        if (!d) return;
        const t = TABS[(TABS.indexOf(state.tab) + d + TABS.length) % TABS.length];
        setTab(t); $("tab-" + t).focus();
      });
    });
    ["lon", "lat"].forEach((id) => $(id).addEventListener("input", () => { state.known = null; $("known").value = ""; detect(); }));
    $("usePrior").addEventListener("change", () => $("lon").value && run());
    $("useKriging").addEventListener("change", () => { $("lon").value && run(); state.modern && runModern(true); writeHash(); });
    $("region").addEventListener("change", () => { fillProvinces(); detect(); $("lon").value && run(); });
    $("eprovince").addEventListener("change", () => { detect(); $("lon").value && run(); });
    $("confLevel").addEventListener("change", () => { renderAnswer(); writeHash(); });
    $("gridStep").addEventListener("change", () => { drawGrid(); renderLegend(); writeHash(); });
    $("modernForm").addEventListener("submit", (e) => { e.preventDefault(); runModern(); });
    $("clearFinder").addEventListener("click", () => clearFinder());
    ["finderMethod", "finderN", "finderSpace", "invProvince"].forEach((id) => $(id).addEventListener("change", () => {
      if (id === "finderMethod") { drawGrid(); renderLegend(); updateNotice(); }
      state.modern && runModern(true);
    }));
    $("shareBtn").addEventListener("click", share);
    $("downloadBtn").addEventListener("click", downloadTable);
    $("llmBtn").addEventListener("click", toggleLlm);
    $("llmCopy").addEventListener("click", copyPrompt);
    $("llmQuestion").addEventListener("input", updatePrompt);
    $("llmDetails").addEventListener("toggle", updatePrompt);
    map.on("click", (e) => {
      if (state.tab === "forward") return;
      $("mlat").value = e.latlng.lat.toFixed(4); $("mlon").value = L.Util.wrapNum(e.latlng.lng, [-180, 180], true).toFixed(4);
      runModern();
    });
    const labelsAt = () => $("map").classList.toggle("nolabels", isEmpire() && map.getZoom() < 5);
    map.on("zoomend", labelsAt);
    map.on("overlayadd overlayremove", (e) => {
      if (e.layer === layers.known && e.type === "overlayadd") drawKnownSites();
      if (e.layer === layers.regions && e.type === "overlayadd") drawRegions();
      if (e.layer === layers.grid) drawGrid();
      if (e.layer === layers.zones) drawZones();
      renderLegend(); writeHash();
    });
    const p = new URLSearchParams(location.hash.slice(1));
    // old links: mode=hispania (the 241 places) opens the 241 mode; no mode opens the validated 98
    const want = p.get("mode") === "hispania" ? "h241" : p.get("mode");
    await switchMode(MODES[want] ? want : "h98", true);
    fromHash();
  }

  async function switchMode(key, first) {
    let data;
    try { data = await loadBundle(key); } catch (e) {
      showMsg("Could not load the models (" + e.message + "). Serve this folder over HTTP: python -m http.server -d calculator");
      return;
    }
    if (!first && key === mode) return;
    mode = key; calc = data.calc;
    document.body.dataset.mode = key;
    document.querySelectorAll("[data-mode]").forEach((b) => b.setAttribute("aria-pressed", String(b.dataset.mode === key)));
    const kind = MODES[key].kind;
    document.body.dataset.kind = kind;
    document.querySelectorAll(".only-hispania").forEach((el) => (el.hidden = kind !== "hispania"));
    document.querySelectorAll(".only-empire").forEach((el) => (el.hidden = kind !== "empire"));
    $("sub").textContent = MODES[key].title;
    document.title = "Ptolemy calculator - " + MODES[key].title;
    $("known").options[0].textContent = `Load one of the ${thousands(MODES[key].n)} known places…`;
    $("methods").innerHTML = ""; buildMethods(data.models);
    while ($("known").options.length > 1) $("known").remove(1);
    buildKnown(data.models);
    $("examples").innerHTML = key === "empire"
      ? 'Examples: <a href="#" data-ex="Roma">Roma</a> · <a href="#" data-ex="Alexandreia [4.05.09.03]">Alexandria</a> · <a href="#" data-ex="Lugdunum Metropolis">Lugdunum (Lyon)</a> · <a href="#" data-ex="Athenai">Athens</a> · <a href="#" data-ex="Carthago Nova">Carthago Nova</a>'
      : 'Examples: <a href="#" data-ex="TOLETUM">Toletum</a> · <a href="#" data-ex="CORDUBA">Corduba</a> · <a href="#" data-ex="EMERITA AUGUSTA">Emerita</a> · <a href="#" data-ex="TARRACO">Tarraco</a>';
    document.querySelectorAll("[data-ex]").forEach((a) =>
      a.addEventListener("click", (e) => { e.preventDefault(); setTab("forward"); loadKnown(a.dataset.ex); }));
    if (kind === "empire") { buildRegionSelect(data.models); fillAbout(data.models); }
    buildFinderControls(data); fillFinderAbout(data); fillPaperAbout(); fillKriging();
    layers.zones.clearLayers();
    layers.known.clearLayers(); layers.regions.clearLayers();
    map.removeLayer(layers.known); map.removeLayer(layers.regions);
    buildLayerControl();
    const h = MODES[key].home;
    if (!first) clearAll(true);
    map.setView([h[0], h[1]], h[2], { animate: false });
    $("map").classList.toggle("nolabels", isEmpire() && h[2] < 5);
    setTab(state.tab, { keepMsg: true, silent: true });
  }

  // ---------------------------------------------------------------- tabs
  const TAB_TEXT = {
    finder: ["Type a modern position or <b>click on the map</b>: which Ptolemy entries could be this site?", "Find candidates"],
    inverse: ["Type a modern position or <b>click on the map</b>: which coordinates would Ptolemy have written for it?", "Where would Ptolemy put it?"],
  };
  function setTab(tab, opts) {
    if (!TABS.includes(tab)) tab = "forward";
    state.tab = tab;
    document.querySelectorAll(".tabs [data-tab]").forEach((b) => b.setAttribute("aria-selected", String(b.dataset.tab === tab)));
    document.querySelectorAll("[data-tabs]:not(.results)").forEach((el) => (el.hidden = !el.dataset.tabs.split(" ").includes(tab)));
    if (tab !== "forward") { $("modernHint").innerHTML = TAB_TEXT[tab][0]; $("modernGo").textContent = TAB_TEXT[tab][1]; }
    if (!(opts && opts.keepMsg)) showMsg("");
    document.querySelectorAll(".only-hispania").forEach((el) => (el.hidden = el.hidden || isEmpire()));
    document.querySelectorAll(".only-empire").forEach((el) => (el.hidden = !isEmpire() || el.hidden));
    $("map").classList.toggle("picking", tab !== "forward");
    renderAnswer(); refreshMap(true); drawGrid(); renderLegend(); updatePrompt(); updateNotice();
    if (!(opts && opts.silent)) writeHash();
  }
  // The paper validates the correction only on the 98 curated cities of Hispania: say so whenever
  // the answer comes from a method fitted on the 241 places or from the Empire models.
  function updateNotice() {
    const el = $("validNotice");
    if (!el || !calc) return;
    const methods = Object.values(calc.methods || {});
    const ids = state.tab === "finder" ? [$("finderMethod").value || "paper1"] : selectedMethods();
    const unvalidated = methods.filter((m) => ids.includes(m.id) && m.trained_on !== 98);
    const text = isEmpire()
      ? "The Roman Empire models (13 regions) are an extension that the paper has not validated: the paper's method is refitted region by region; use its ellipses (and the circles of the other models) as indicative only."
      : mode === "h241"
        ? "This mode refits the paper's method on the 241 places of Hispania (the 98 curated cities and 143 more places): an extension that the paper has not validated."
        : unvalidated.length
          ? `The selected method${unvalidated.length > 1 ? "s" : ""} (${unvalidated.map((m) => esc(shortLabel(m))).join("; ")}) ${unvalidated.length > 1 ? "were" : "was"} fitted on the 241 places; only the paper's method on the 98 cities is validated in the paper.`
          : "";
    $("validNoticeText").innerHTML = text;
    el.hidden = !text;
    // badge: green = the fit validated in the paper (98 cities, paper method); amber = an extension
    const ok = mode === "h98" && ids.length && ids.every(isPaper);
    const b = $("validBadge");
    b.className = "badge " + (ok ? "ok" : "warn");
    b.innerHTML = ok ? "✓ Validated in the paper (JCH) · 98 curated cities"
      : mode === "h98" ? "⚠ Other model selected · not the validated fit" : "⚠ Extension · not validated in the paper (indicative)";
  }

  function buildMethods(models) {
    const box = $("methods");
    const add = (parent, id, label, small, checked) => {
      const lab = document.createElement("label");
      lab.className = "method";
      lab.innerHTML =
        `<input type="checkbox" name="method" value="${id}" ${checked ? "checked" : ""}>` +
        `<span class="dot" style="background:${colorFor(id)}"></span><span>${esc(label)}<small>${small}</small></span>`;
      lab.querySelector("input").addEventListener("change", () => {
        if (!selectedMethods().length) { lab.querySelector("input").checked = true; return; } // keep at least one
        $("lon").value && run();
        state.modern && runModern(true);
        drawGrid(); drawZones(); renderLegend(); writeHash(); updateNotice();
      });
      parent.appendChild(lab);
    };
    const pm = (id) => paperMetrics(id), where = isEmpire() ? " (13 regions, weighted)" : "";
    const m1 = pm("paper1");
    add(box, "paper1", calc.paperLabel("paper1"),
      `the paper's method · leave-one-out ${fmt(m1.loo_mae_km, 1)} km, spatial blocks ${fmt(m1.block_mae_km, 1)} km${where} · 1σ ellipse + 90 % region`, true);
    const det = document.createElement("details");
    det.className = "others";
    det.innerHTML = "<summary>Other models <span class=\"opt\">(comparison; not the paper's method)</span></summary>";
    ["paper2", "paper3"].forEach((id) => {
      const m = pm(id);
      add(det, id, calc.paperLabel(id), `leave-one-out ${fmt(m.loo_mae_km, 1)} km, spatial blocks ${fmt(m.block_mae_km, 1)} km${where} ` +
        `(order 1: ${fmt(m1.loo_mae_km, 1)} / ${fmt(m1.block_mae_km, 1)} km)`, false);
    });
    const others = (calc.paperBundle && calc.paperBundle.other_models) || {};
    models.methods.forEach((m) => {
      const mae = m.loo_metrics && m.loo_metrics.mae_km, ob = others[m.id];
      // spatial blocks of the pipeline's cv_spatial stage (its own k-means blocks; Hispania only)
      const blocks = ob ? `, spatial blocks ${fmt(ob.block_mae_km, 1)} km (${ob.n_blocks} blocks)` : ", spatial blocks not computed";
      add(det, m.id, shortLabel(m), `${m.prior ? "+ prior · " : ""}circles · leave-one-out ${fmt(mae, 1)} km${blocks}${isEmpire() ? "" : " (on the 98)"}`, false);
    });
    box.appendChild(det);
  }
  /** The kriging option: its validated errors in this mode. */
  function fillKriging() {
    const k = krigingMetrics(), el = $("krigingInfo");
    const base = `leave-one-out ${fmt(k.ols_loo_mae_km, 1)} → ${fmt(k.loo_mae_km, 1)} km`;
    if (mode === "h98") {
      const paper = calc.paperModel().rec.paper;
      el.innerHTML = `order-1 map only. In the paper ${fmt(paper.ols_loo_mae_km, 1)} → <b>${fmt(paper.kriging_loo_mae_km, 1)} km</b>, with the kriging weights at the town's true site; ` +
        `for a new place only its predicted position is known, and there the 98 give ${base} (no gain).`;
    } else el.innerHTML = `order-1 map only · ${base}${isEmpire() ? " (13 regions, weighted)" : ""}, kriging at the predicted position.`;
  }

  function buildKnown(models) {
    const sel = $("known");
    const byGroup = {};
    const key = (p) => (isEmpire() ? `${(models.regions.find((r) => r.id === p.region) || {}).name || p.region} · ${p.province}` : p.province);
    knownIndices().forEach((i) => { const p = models.places[i]; (byGroup[key(p)] = byGroup[key(p)] || []).push([p.name, i, p]); });
    Object.keys(byGroup).sort().forEach((grp) => {
      const g = document.createElement("optgroup");
      g.label = grp;
      byGroup[grp].sort((a, b) => a[0].localeCompare(b[0])).forEach(([name, i, p]) => {
        const o = document.createElement("option");
        o.value = String(i);
        o.textContent = isEmpire() ? name : name + (p.type !== "city" ? ` (${p.type.replace("_", " ")})` : "");
        g.appendChild(o);
      });
      sel.appendChild(g);
    });
  }

  function buildRegionSelect(models) {
    const sel = $("region");
    sel.innerHTML = '<option value="">Automatic (nearest known places)</option>' +
      models.regions.slice().sort((a, b) => a.name.localeCompare(b.name))
        .map((r) => `<option value="${r.id}">${esc(r.name)} (${r.n_places} places)</option>`).join("");
    fillProvinces();
  }

  function fillProvinces() {
    if (!isEmpire()) return;
    const reg = $("region").value, sel = $("eprovince");
    const prov = Object.entries(calc.models.province_region).filter(([, r]) => !reg || r === reg).map(([p]) => p).sort();
    sel.innerHTML = '<option value="">Automatic (nearest known places)</option>' + prov.map((p) => `<option>${esc(p)}</option>`).join("");
  }

  /** Live "detected region" line while typing (empire mode). */
  function detect() {
    const el = $("detected");
    if (!isEmpire()) return;
    let lon, lat;
    try { lon = PtolemyCalc.parseAngle($("lon").value); lat = PtolemyCalc.parseAngle($("lat").value); } catch (e) { el.textContent = ""; return; }
    const a = calc.assign(lat, lon, { region: $("region").value || undefined, province: $("eprovince").value || undefined });
    if (!a) { el.textContent = ""; return; }
    el.className = "hint " + (a.modelled ? "ok" : "warn");
    el.textContent = a.modelled
      ? `Detected: ${regionName(a.region)} · ${a.province}` + ($("region").value || $("eprovince").value ? " (chosen by hand)" : "")
      : `Not modelled: nearest known places are in ${a.region} (${a.province}), ${calc.models.reasons[a.why] || "not modelled"}. Choose a region by hand to extrapolate.`;
  }

  function drawRegions() {
    layers.regions.clearLayers();
    if (!isEmpire()) return;
    calc.models.regions.forEach((r) => {
      const [x0, y0, x1, y1] = r.bbox;
      L.rectangle([[y0, x0], [y1, x1]], { color: "#7a5195", weight: 1, dashArray: "4 3", fillOpacity: 0.03 })
        .bindTooltip(`<b>${esc(r.name)}</b><br>${r.n_places} places · ${r.n_provinces} provinces<br>leave-one-out error ${fmt(r.loo_mae_km, 0)} km (best method)`, { sticky: true, className: "tip" })
        .addTo(layers.regions);
    });
  }

  function fillAbout(models) {
    const best = models.methods.find((m) => m.id === "best"), base = models.methods.find((m) => m.id === "baseline");
    $("eBest").textContent = fmt(best.loo_metrics.mae_km, 0);
    $("eBase").textContent = fmt(base.loo_metrics.mae_km, 0);
    $("eCov").textContent = `${fmt(100 * best.loo_metrics.coverage_80, 0)} % / ${fmt(100 * best.loo_metrics.coverage_90, 0)} %`;
    $("eRegions").innerHTML = models.regions.slice().sort((a, b) => a.loo_mae_km - b.loo_mae_km)
      .map((r) => `<tr><td>${esc(r.name)}</td><td class="num">${r.n_places}</td><td class="num">${r.n_provinces}</td><td class="num">${fmt(r.pct_confident, 0)} %</td><td class="num">${fmt(r.loo_mae_km, 0)} km</td></tr>`).join("");
    const byReg = {};
    models.excluded.forEach((e) => (byReg[e.region_id + " " + e.region] = byReg[e.region_id + " " + e.region] || []).push(e));
    $("eExcluded").innerHTML = Object.entries(byReg).sort()
      .map(([k, v]) => `<li><b>${esc(k.slice(5))}</b> (${esc(k.slice(0, 4))}): ${v.reduce((s, e) => s + e.n, 0)} places, ${esc(v.map((e) => e.reason).filter((x, i, a) => a.indexOf(x) === i).join("; "))}</li>`).join("");
    $("eNExcluded").textContent = String(models.not_modelled.length);
  }

  function buildMap() {
    map = L.map("map", { zoomControl: true, preferCanvas: true, maxZoom: 18 }).setView([40.0, -4.0], 6);
    const base = {};
    BASEMAPS.forEach((b, i) => {
      const t = L.tileLayer(b.url, b.opts);
      base[b.name] = t;
      if (i === 0) t.addTo(map);
    });
    layers.base = base;
    L.control.scale({ metric: true, imperial: false }).addTo(map);
    layers.fCircles = L.layerGroup(); layers.cCircles = L.layerGroup();
    layers.circles = L.layerGroup([layers.fCircles, layers.cCircles]).addTo(map);
    layers.out = L.layerGroup().addTo(map);
    layers.cand = L.layerGroup().addTo(map);
    layers.grid = L.layerGroup();
    layers.zones = L.layerGroup();
    layers.known = L.layerGroup();
    layers.regions = L.layerGroup();
    // the map column follows the height of the input panel (mode switch, advanced options)
    if (window.ResizeObserver) new ResizeObserver(() => map.invalidateSize({ animate: false })).observe($("map"));
  }

  /** Layer control: base maps and the overlays (circles, Ptolemy's grid, known sites, regions). */
  function buildLayerControl() {
    if (layerControl) layerControl.remove();
    const overlays = { "Ellipses and circles": layers.circles, "Ptolemy's grid": layers.grid, "Zone ellipses (paper, 1σ)": layers.zones };
    overlays[`Known sites (${thousands(MODES[mode].n)})`] = layers.known;
    if (isEmpire()) overlays["Empire regions"] = layers.regions;
    layerControl = L.control.layers(layers.base, overlays, { position: "topright", collapsed: window.innerWidth < 900 }).addTo(map);
  }

  function drawKnownSites() {
    layers.known.clearLayers();
    knownIndices().map((i) => calc.places[i]).forEach((p) => L.circleMarker([p.lat, p.lon], { radius: 3, weight: 0, fillColor: "#555", fillOpacity: 0.55 })
      .bindTooltip(p.name, { className: "tip" }).addTo(layers.known));
  }

  // ---------------------------------------------------------------- Ptolemy's grid on the map
  /** Methods whose grid is drawn: the one of the finder, or the ticked methods. */
  function gridMethods() {
    if (state.tab === "finder") return [$("finderMethod").value || "paper1"];
    const ids = selectedMethods();
    return ids.length ? ids : ["paper1"];
  }
  function cachedGrid(id, step) {
    const k = `${mode}|${id}|${step}`;
    if (!gridCache.has(k)) gridCache.set(k, isPaper(id) ? calc.paperGrid(id, step) : calc.ptolemyGrid(id, step));
    return gridCache.get(k);
  }
  function drawGrid() {
    layers.grid.clearLayers();
    if (!calc || !map.hasLayer(layers.grid)) return;
    const step = Number($("gridStep").value) || 1, every = isEmpire() ? 10 : PtolemyCalc.GRID.majorEvery;
    gridMethods().forEach((id, k) => {
      const col = colorFor(id), ends = new Map();
      cachedGrid(id, step).forEach((ln) => {
        const major = Math.abs(ln.value % every) < 1e-9;
        PtolemyCalc.gridSegments(ln).forEach((seg) => {
          L.polyline(seg, { color: col, weight: major ? 1.8 : 0.8, opacity: major ? 0.9 : 0.55, interactive: false }).addTo(layers.grid);
          if (k === 0 && major) {
            // label at the west end of a parallel / the south end of a meridian
            const key = ln.kind + ln.value + (ln.region || "");
            seg.forEach((pt) => {
              const cur = ends.get(key), v = ln.kind === "lat" ? pt[1] : pt[0];
              if (!cur || v < cur.v) ends.set(key, { v, pt, ln });
            });
          }
        });
      });
      ends.forEach(({ pt, ln }) => {
        const txt = `${ln.value}° ${ln.kind === "lat" ? "N" : "E"}`;
        L.marker(pt, { interactive: false, keyboard: false, icon: L.divIcon({ className: "gl", iconSize: [0, 0],
          html: `<span class="${ln.kind}" style="color:${col}">${txt}</span>` }) }).addTo(layers.grid);
      });
    });
  }

  // ---------------------------------------------------------------- zone ellipses of the paper method
  /** Paper method whose zones are drawn: the finder's, or the first ticked paper method. */
  function zoneMethod() {
    if (state.tab === "finder" && isPaper($("finderMethod").value)) return $("finderMethod").value;
    return selectedMethods().find(isPaper) || "paper1";
  }
  function drawZones() {
    layers.zones.clearLayers();
    if (!calc || !map.hasLayer(layers.zones)) return;
    const id = zoneMethod(), col = colorFor(id);
    calc.paperZones(id).forEach((z) => {
      const pm = calc.paperAreas[z.area], pr = { lat: z.lat, lon: z.lon, sigma: z.s };
      L.polygon(pm.ring(pr, 1, 48), { color: col, weight: 1, opacity: 0.7, fillOpacity: 0.04, interactive: true })
        .bindTooltip(`Zone at Ptolemy ${z.ptol_lon}° E, ${z.ptol_lat}° N<br>1σ ${fmt(z.a_km, 0)} × ${fmt(z.b_km, 0)} km · 90 % region ${fmt(z.q90 * z.a_km, 0)} × ${fmt(z.q90 * z.b_km, 0)} km`, { className: "tip", sticky: true })
        .addTo(layers.zones);
    });
  }

  // ---------------------------------------------------------------- legend
  function renderLegend() {
    const el = $("legend"), parts = [];
    if (state.tab === "forward" && state.last && !(isEmpire() && !state.last.res[0].modelled)) {
      state.last.res.forEach((r) => parts.push(`<div><i style="background:${colorFor(r.id)}"></i>${esc(methodName(r.id))}${r.kriging ? " + kriging" : ""}</div>`));
      if (state.last.known) parts.push("<div>★ real site</div>");
      const anyP = state.last.res.some((r) => r.paper), anyC = state.last.res.some((r) => !r.paper);
      parts.push(`<div>${anyP ? "ellipses: solid = 90 % region · dashed = 1σ" : ""}${anyP && anyC ? "<br>" : ""}${anyC ? "circles: solid = 90 % · dashed = 80 %" : ""}</div>`);
    } else if (state.tab === "finder" && state.modern && state.modern.modelled) {
      parts.push('<div>★ modern site</div><div><i style="background:#5b2c83"></i>candidate, not identified</div>' +
        '<div><i style="background:#6b7a89"></i>candidate, identified</div>' +
        `<div>${state.modern.paper ? "ellipses = 90 % regions of the top 5 · dashed = 1σ of no. 1" : "circles = 90 % of the top 5"}</div>`);
    } else if (state.tab === "inverse" && state.modern && state.modern.modelled) parts.push("<div>★ modern site</div>");
    if (map && map.hasLayer(layers.grid)) {
      gridMethods().forEach((id) => parts.push(`<div><i class="ln" style="background:${colorFor(id)}"></i>Ptolemy's grid · ${esc(methodName(id))}</div>`));
      parts.push(`<div class="note">grid every ${$("gridStep").value}° · labels in Ptolemy's degrees</div>`);
    }
    if (map && map.hasLayer(layers.zones)) parts.push(`<div class="note">zone ellipses (1σ) at every second node of Ptolemy's grid · ${esc(methodName(zoneMethod()))}</div>`);
    el.innerHTML = parts.join("");
    el.style.display = parts.length ? "block" : "none";
  }

  // ---------------------------------------------------------------- known places
  function onKnown() {
    const v = $("known").value;
    if (v !== "") { setTab("forward"); loadKnown(Number(v)); }
  }
  function loadKnown(ref) {
    const idx = typeof ref === "number" ? ref : calc.places.findIndex((p) => p.name === ref);
    if (idx < 0) return;
    const p = calc.places[idx];
    $("known").value = String(idx);
    $("lon").value = String(p.ptol_lon);
    $("lat").value = String(p.ptol_lat);
    $("name").value = p.name;
    $("province").value = ""; $("region").value = ""; fillProvinces(); $("eprovince").value = "";
    state.known = idx;
    run();
  }

  // ---------------------------------------------------------------- forward run
  function selectedMethods() {
    return Array.from(document.querySelectorAll("input[name=method]:checked")).map((x) => x.value);
  }

  function run() {
    showMsg("");
    ["lon", "lat"].forEach((id) => $(id).classList.remove("bad"));
    let lon, lat;
    try { lon = PtolemyCalc.parseAngle($("lon").value); } catch (e) { $("lon").classList.add("bad"); showMsg("Longitude: " + e.message); return; }
    try { lat = PtolemyCalc.parseAngle($("lat").value); } catch (e) { $("lat").classList.add("bad"); showMsg("Latitude: " + e.message); return; }
    const ids = selectedMethods();
    if (!ids.length) { showMsg("Choose at least one method (Advanced options)."); return; }
    if (!isEmpire() && (lat < 30 || lat > 46 || lon < -2 || lon > 22))
      showMsg("Heads up: these coordinates are far from Ptolemy's Hispania (longitude 0–22°, latitude 34–46°); the result is an extrapolation.");

    const known = state.known !== null ? calc.places[state.known] : null;
    const opts = { prior: $("usePrior").checked };
    if (isEmpire()) {
      if ($("region").value) opts.region = $("region").value;
      if ($("eprovince").value) opts.province = $("eprovince").value;
    } else if ($("province").value) opts.province = $("province").value;
    if (known) {
      Object.assign(opts, { gap: known.gap, isNew: !known.original, lowConf: known.low_conf });
      if (!opts.province) opts.province = known.province;
      if (isEmpire() && !opts.region) opts.region = known.region;
    }
    const kriging = $("useKriging").checked;
    const res = ids.map((id) => (isPaper(id)
      ? { ...calc.paperPredict(id, lat, lon, { region: opts.region, province: opts.province, kriging }), id }
      : { id, ...calc.predict(id, lat, lon, opts) }));
    detect();
    if (isEmpire() && !res[0].modelled) {
      $("table").tHead.innerHTML = ""; $("table").tBodies[0].innerHTML = ""; $("resTitle").textContent = "";
      showMsg(`Not modelled: the nearest known places are in ${res[0].region} (${res[0].province}), ${calc.models.reasons[res[0].why] || "not modelled"}. Choose a region by hand to extrapolate, or see the list of regions below.`);
      state.last = { lon, lat, res, known, name: $("name").value.trim(), opts, ids };
      renderAnswer(); refreshMap(true); renderLegend(); updatePrompt();
      return;
    }
    res.forEach((r) => {
      let best = [Infinity, null, -1];
      calc.places.forEach((p, i) => {
        if (known && i === state.known) return;
        const d = PtolemyCalc.haversineKm(r.lat, r.lon, p.lat, p.lon);
        if (d < best[0]) best = [d, p.name, i];
      });
      r.nearest = { km: best[0], name: best[1] };
      if (known) {
        r.err = PtolemyCalc.haversineKm(r.lat, r.lon, known.lat, known.lon);
        if (r.paper) {
          // leave-one-out prediction of the paper method (exported with the fit; Empire: leave-one-site-out)
          const pm = calc.paperModel(r.region), k = pm ? pm.rec.place_index.indexOf(state.known) : -1;
          const lp = k < 0 ? null : r.kriging ? pm.kr.loo[k] : pm.models[r.degree].loo[k];
          r.loo = lp ? PtolemyCalc.haversineKm(lp[0], lp[1], known.lat, known.lon) : null;
        } else r.loo = known.loo[r.id] ? known.loo[r.id][2] : null;
      }
    });
    state.last = { lon, lat, res, known, name: $("name").value.trim(), opts, ids };
    renderTable(); renderAnswer(); refreshMap(true); drawGrid(); renderLegend(); writeHash(); updatePrompt();
  }

  // ---------------------------------------------------------------- the answer (one sentence)
  const usable = () => {
    if (state.tab === "forward") return state.last && !(isEmpire() && !state.last.res[0].modelled) ? "forward" : null;
    return state.modern && state.modern.modelled ? state.tab : null;
  };

  function forwardAnswer() {
    const L0 = state.last, r = L0.res.find((x) => x.id === "paper1") || L0.res.find((x) => x.id === "best") || L0.res[0], cl = confLevel();
    const at = `Ptolemy ${PtolemyCalc.ptolemyText(L0.lon)}° E, ${PtolemyCalc.ptolemyText(L0.lat)}° N`;
    const subject = L0.name ? `${esc(nice(L0.name))} (${at})` : `The place at ${at}`;
    const where = isEmpire() ? ` in ${esc(regionName(r.region))} (${esc(r.province)})` : "";
    let text, note;
    if (r.paper) {
      text = `${subject} most likely lay at <b>${fmtLat(r.lat)}, ${fmtLon(r.lon)}</b>${where}, within an ellipse of semi-axes <b>${fmt(r.q90 * r.a_km, 0)} × ${fmt(r.q90 * r.b_km, 0)} km</b> ` +
        `(90 % region; 1σ ellipse ${fmt(r.a_km, 0)} × ${fmt(r.b_km, 0)} km, major axis ${fmt(r.azimuth_deg, 0)}° from north).`;
      const krNote = r.kriging ? ` + kriging of the neighbours' residuals (leave-one-out ${fmt(krigingMetrics().loo_mae_km, 1)} km at the predicted position)` : "";
      note = `Method: ${esc(methodName(r.id))}${krNote}${r.id === "paper1" && !r.kriging ? (mode === "h98" ? " (validated in the paper)" : " (the paper's method, refitted on this data)") : ""}.`;
    } else {
      text = `${subject} most likely lay at <b>${fmtLat(r.lat)}, ${fmtLon(r.lon)}</b>${where}, within about <b>${fmt(radiusOf(r), 0)} km</b> (${cl} % confidence).`;
      note = `Method: ${esc(shortLabel(calc.methods[r.id]))}${r.id === "best" ? " (lowest leave-one-out error of the circle methods)" : ""} · confidence ${r.confidence_level}.`;
    }
    if (L0.res.length > 1) note += ` ${L0.res.length - 1} other method${L0.res.length > 2 ? "s are" : " is"} in the detailed results.`;
    if (L0.known) note += ` ${esc(nice(L0.known.name))} is a known place: the real site is ${fmt(r.err, 0)} km from this position (optimistic, it was used to fit the map; leave-one-out error ${r.loo === null ? "–" : fmt(r.loo, 0) + " km"}).`;
    return [text, note];
  }
  function finderAnswer() {
    const M = state.modern, cl = confLevel();
    if (!M.rows.length) return ["No candidate entry found for this position.", ""];
    const t = M.rows[0], inside = cl === 80 ? t.in80 : t.in90;
    const ident = t.identified ? `identified as ${esc(t.identification)}` : "not identified";
    const text = M.paper
      ? `The Ptolemy entry that fits ${fmtLat(M.lat)}, ${fmtLon(M.lon)} best is <b>${esc(t.name)}</b> (${esc(t.catalogue_id)}, ${ident}): ` +
        `its predicted position is <b>${fmt(t.distance_km, 0)} km</b> away, d = <b>${fmt(t.d_sigma, 2)} σ</b> (P = ${fmt(t.P, 2)}), ${t.in90 ? "inside" : "outside"} its 90 % region.`
      : `The Ptolemy entry that fits ${fmtLat(M.lat)}, ${fmtLon(M.lon)} best is <b>${esc(t.name)}</b> (${esc(t.catalogue_id)}, ${ident}): ` +
        `its predicted position is <b>${fmt(t.distance_km, 0)} km</b> away, ${inside ? "inside" : "outside"} its ${cl} % circle.`;
    const v = M.paper ? paperFinderValidation()
      : calc.catalogue && calc.catalogue.data.validation ? calc.catalogue.data.validation.best.sites : null;
    let note = `${M.rows.length - 1} more candidate${M.rows.length === 2 ? " is" : "s are"} in the table. These are model suggestions, not identifications.`;
    if (v) note += ` In leave-one-out tests the true entry was the first candidate for ${pct(v.top1)} of the known places and among the top 10 for ${pct(v.top10)}.`;
    return [text, note];
  }
  function inverseAnswer() {
    const M = state.modern, r = M.inv.find((x) => x.method === "paper1") || M.inv.find((x) => x.method === "best") || M.inv[0];
    if (!r) return ["No inverse available for this position.", ""];
    const text = `Ptolemy would have written this place at about <b>${esc(r.ptol_lon_text)}° E, ${esc(r.ptol_lat_text)}° N</b> ` +
      `(± ${fmt(r.pm_lon, 1)}° in longitude and ± ${fmt(r.pm_lat, 1)}° in latitude at 90 % confidence).`;
    if (r.paper) return [text, `Map: ${esc(methodName(r.method))}, undone exactly (Newton's method for orders 2–3). The spread is the 90 % region carried back through the map.`];
    return [text, `Map: ${esc(calc.methodLabel(r.method).replace(/ \+ terrain prior$/, ""))}, undone exactly (the terrain prior cannot be undone). The spread is always the 90 % one.`];
  }
  function renderAnswer() {
    const kind = usable();
    $("answer").hidden = !kind;
    ["resForward", "resFinder", "resInverse"].forEach((id) => ($(id).hidden = true));
    if (!kind) return;
    const [text, note] = kind === "forward" ? forwardAnswer() : kind === "finder" ? finderAnswer() : inverseAnswer();
    $("answerText").innerHTML = text; $("answerNote").innerHTML = note;
    $({ forward: "resForward", finder: "resFinder", inverse: "resInverse" }[kind]).hidden = false;
  }

  function renderTable() {
    const { res, known, name, lat, lon } = state.last;
    $("resTitle").textContent = (name ? name + " · " : "") + `Ptolemy ${fmt(lon, 4)}, ${fmt(lat, 4)}`;
    const anyP = res.some((r) => r.paper), anyC = res.some((r) => !r.paper);
    const u1 = [anyP && "1σ ellipse", anyC && "±80 %"].filter(Boolean).join(" / "), u2 = [anyP && "90 % region", anyC && "±90 %"].filter(Boolean).join(" / ");
    const head = ["Method", "Latitude", "Longitude", u1, u2, anyP ? "Axis / confidence" : "Confidence", isEmpire() ? "Region · province" : "Province", "Nearest known site"];
    if (known) head.push("Error vs real site", "Leave-one-out error");
    $("table").tHead.innerHTML = "<tr>" + head.map(thCell).join("") + "</tr>";
    $("table").tBodies[0].innerHTML = res.map((r) => {
      const c = colorFor(r.id);
      const m = r.paper ? null : calc.methods[r.id];
      const name = r.paper ? esc(methodName(r.id)) + (r.kriging ? " + kriging" : "") : esc(shortLabel(m)) + (m.prior && $("usePrior").checked ? " + prior" : "");
      let row = `<td><span class="dot" style="background:${c}"></span>${name}</td>` +
        `<td class="num">${fmt(r.lat, 5)}</td><td class="num">${fmt(r.lon, 5)}</td>` +
        (r.paper
          ? `<td class="num">${fmt(r.a_km, 0)} × ${fmt(r.b_km, 0)} km</td><td class="num">${fmt(r.q90 * r.a_km, 0)} × ${fmt(r.q90 * r.b_km, 0)} km</td><td class="num">${fmt(r.azimuth_deg, 0)}° from N</td>`
          : `<td class="num">${fmt(r.radius_80, 0)} km</td><td class="num">${fmt(r.radius_90, 0)} km</td><td class="lvl-${r.confidence_level}">${r.confidence_level}</td>`) +
        `<td>${isEmpire() ? esc(regionName(r.region)) + " · " : ""}${esc(r.province)}</td>` +
        `<td>${esc(r.nearest.name)} (${fmt(r.nearest.km, 0)} km)</td>`;
      if (known) row += `<td class="num">${fmt(r.err, 1)} km</td><td class="num">${r.loo === null ? "–" : fmt(r.loo, 1) + " km"}</td>`;
      return `<tr>${row}</tr>`;
    }).join("");
    const note = $("knownNote");
    note.hidden = !known;
    if (known) note.textContent = `${known.name} is one of the ${thousands(MODES[mode].n)} known places, so these maps were fitted with it: "Error vs real site" is optimistic. "Leave-one-out error" is the honest test (the place left out of the fit).`;
  }

  function copyBib(e) {
    const text = $(e.currentTarget.dataset.copy).textContent;
    const ok = () => ($("citeCopied").textContent = "BibTeX copied.");
    const no = () => ($("citeCopied").textContent = "Copy not available; open the BibTeX box below and copy by hand.");
    (navigator.clipboard ? navigator.clipboard.writeText(text) : Promise.reject()).then(ok, no);
    setTimeout(() => ($("citeCopied").textContent = ""), 3000);
  }

  function clearAll(keepView) {
    ["lon", "lat", "name"].forEach((id) => ($(id).value = ""));
    $("known").value = ""; $("province").value = ""; $("region").value = ""; if (isEmpire()) fillProvinces(); $("eprovince").value = "";
    $("detected").textContent = ""; state.known = null; state.last = null;
    showMsg("");
    $("table").tHead.innerHTML = ""; $("table").tBodies[0].innerHTML = ""; $("resTitle").textContent = "";
    $("knownNote").hidden = true;
    clearFinder(true);
    renderAnswer(); refreshMap(); renderLegend();
    history.replaceState(null, "", location.pathname);
    writeHash();
    if (keepView !== true) { const h = MODES[mode].home; map.setView([h[0], h[1]], h[2], { animate: false }); }
  }

  // ---------------------------------------------------------------- the paper method: About and validation
  /** Leave-one-out validation of the paper finder (true entry's rank), settlements and ports. */
  function paperFinderValidation() {
    if (!isEmpire()) return calc.paperModel().rec.finder_validation.sites;
    // Empire: each region validated on its own entries (weighted by the places tested)
    const out = { top1: 0, top5: 0, top10: 0, n: 0, within_region: true };
    Object.values(calc.paperAreas).forEach((pm) => {
      const v = pm.rec.finder_validation && pm.rec.finder_validation.sites;
      if (!v) return;
      ["top1", "top5", "top10"].forEach((k) => (out[k] += v.n * v[k])); out.n += v.n;
    });
    if (!out.n) return null;
    ["top1", "top5", "top10"].forEach((k) => (out[k] /= out.n));
    return out;
  }
  function fillPaperAbout() {
    const rows = [], cell = (m, kr) => `<td class="num">${fmt(m.loo_mae_km, 1)} km</td><td class="num">${kr ? "–" : fmt(m.block_mae_km, 1) + " km"}</td>` +
      `<td class="num">${pct(m.cov_1sigma)}</td><td class="num">${pct(m.cov_90)}</td>`;
    [1, 2, 3].forEach((d) => rows.push(`<tr><td>${esc(calc.paperLabel("paper" + d))}</td>${cell(paperMetrics("paper" + d))}</tr>`));
    const k = krigingMetrics();
    rows.push(`<tr><td>Order 1 + kriging (at the predicted position)</td>${cell(k, true)}</tr>`);
    $("pTable").innerHTML = rows.join("");
    $("pArea").textContent = isEmpire() ? "Roman Empire, 13 regions (each region fitted on its own; leave-one-site-out; averages weighted by places)"
      : mode === "h98" ? "Hispania, the 98 curated cities of the paper" : "Hispania, the 241 known places";
    const v = paperFinderValidation();
    $("pFinder").textContent = v ? `In leave-one-out, the true entry is first for ${pct(v.top1)} of the known places, in the top 5 for ${pct(v.top5)} and in the top 10 for ${pct(v.top10)} (order-1 map, settlements and ports${v.within_region ? "; among the entries of the place's own region" : ""}).` : "";
    const reg = $("pRegions");
    reg.hidden = !isEmpire();
    if (isEmpire()) {
      reg.querySelector("tbody").innerHTML = Object.entries(calc.paperAreas).sort((a, b) => a[1].models[1].metrics.loo_mae_km - b[1].models[1].metrics.loo_mae_km)
        .map(([rid, pm]) => `<tr><td>${esc(regionName(rid))}</td><td class="num">${pm.rec.n}</td>` +
          [1, 2, 3].map((d) => `<td class="num">${fmt(pm.models[d].metrics.loo_mae_km, 0)} / ${fmt(pm.models[d].metrics.block_mae_km, 0)}</td>`).join("") +
          `<td class="num">${fmt(pm.kr.metrics.loo_mae_km, 0)}</td><td class="num">${pct(pm.models[1].metrics.cov_90)}</td></tr>`).join("");
    }
  }

  // ---------------------------------------------------------------- candidate finder and inverse
  const pct = (x) => (x === null || x === undefined || Number.isNaN(x) ? "–" : (100 * x).toFixed(0) + " %");
  function buildFinderControls(data) {
    $("finderMethod").innerHTML = `<option value="paper1" selected>${esc(calc.paperLabel("paper1"))} (the paper)</option>` +
      '<optgroup label="Other models (comparison)">' +
      ["paper2", "paper3"].map((id) => `<option value="${id}">${esc(calc.paperLabel(id))}</option>`).join("") +
      data.models.methods.map((m) => `<option value="${m.id}">${esc(calc.methodLabel(m.id))} (circles)</option>`).join("") + "</optgroup>";
    const provs = isEmpire()
      ? Object.entries(calc.models.province_region).filter(([, r]) => calc.regions[r]).map(([pr, r]) => [pr, `${regionName(r)} · ${pr}`])
      : ["Baetica", "Lusitania", "Tarraconensis"].map((pr) => [pr, pr]);
    provs.sort((a, b) => a[1].localeCompare(b[1]));
    $("invProvince").innerHTML = '<option value="">Automatic (nearest known sites)</option>' +
      provs.map(([v, t]) => `<option value="${esc(v)}">${esc(t)}</option>`).join("");
  }
  function fillFinderAbout(data) {
    const v = data.cands.validation.best.sites, e = data.cands.entries;
    const unid = e.ident.filter((k) => k < 0).length;
    const ids = isEmpire() ? ["eTop1", "eTop5", "eTop10", "eNCand", "eNUnid"] : ["hTop1", "hTop5", "hTop10", "hNCand", "hNUnid"];
    [pct(v.top1), pct(v.top5), pct(v.top10), thousands(e.id.length), thousands(unid)].forEach((t, i) => ($(ids[i]).textContent = t));
  }
  function runModern(noFit) {
    showMsg("");
    ["mlat", "mlon"].forEach((id) => $(id).classList.remove("bad"));
    const lat = Number($("mlat").value.replace(",", ".")), lon = Number($("mlon").value.replace(",", "."));
    if (!$("mlat").value.trim() || !Number.isFinite(lat) || Math.abs(lat) > 90) { $("mlat").classList.add("bad"); showMsg("Latitude: a decimal number between -90 and 90."); return; }
    if (!$("mlon").value.trim() || !Number.isFinite(lon) || Math.abs(lon) > 180) { $("mlon").classList.add("bad"); showMsg("Longitude: a decimal number between -180 and 180."); return; }
    const method = $("finderMethod").value || "paper1", n = Number($("finderN").value), types = $("finderSpace").value;
    const kriging = $("useKriging").checked && method === "paper1";
    const a = calc.assignModern(lat, lon);
    state.modern = { lat, lon, method, n, types, modelled: a.modelled, rows: [], inv: [], paper: isPaper(method), kriging };
    $("candTitle").textContent = `${fmt(lat, 4)}, ${fmt(lon, 4)} · ${isPaper(method) ? calc.paperLabel(method) + (kriging ? " + kriging" : "") : calc.methodLabel(method)}`;
    if (!a.modelled) {
      showMsg(`Not modelled: ${calc.notModelledText(a)}. No candidates or inverse.`);
      $("candTable").tHead.innerHTML = ""; $("candTable").tBodies[0].innerHTML = "";
      $("invTable").tHead.innerHTML = ""; $("invTable").tBodies[0].innerHTML = ""; $("invNote").textContent = "";
    } else {
      if (!isEmpire() && (lat < 35.5 || lat > 44.5 || lon < -10 || lon > 4.5))
        showMsg("Heads up: this point is outside Hispania; the ranking is an extrapolation.");
      state.modern.rows = isPaper(method) ? calc.paperFind(lat, lon, method, n, types, kriging) : calc.findCandidates(lat, lon, method, n, types);
      const io = $("invProvince").value ? { province: $("invProvince").value } : undefined;
      const sel = selectedMethods().length ? selectedMethods() : ["paper1"], ia = calc.inverseAssignment(lat, lon, io);
      const other = sel.filter((id) => !isPaper(id));
      const pinv = sel.filter(isPaper).map((id) => calc.paperInverse(lat, lon, id, ia));
      state.modern.folds = pinv.filter((r) => r.why === "not_invertible").map((r) => methodName(r.method));
      state.modern.inv = pinv.filter((r) => r.modelled).concat(other.length ? calc.inverse(lat, lon, other, io) : []);
      state.modern.inverseOpts = io;
      renderCandidates(); renderInverse();
    }
    renderAnswer(); refreshMap(noFit !== true); renderLegend(); writeHash(); updatePrompt();
  }

  function renderCandidates() {
    const rows = state.modern.rows, P = state.modern.paper;
    const yn = (x) => `<td class="${x ? "yes" : "no"}">${x ? "yes" : "no"}</td>`;
    const head = ["#", "Ptolemy entry", isEmpire() ? "Region · province" : "Province", "Type", "Ptolemy lon", "Ptolemy lat",
      "Predicted lat, lon", "Distance"].concat(P ? ["d (σ)", "P = exp(−d²/2)", "In 1σ", "In 90 %"] : ["Distance / r90", "Level", "In 80 %", "In 90 %"], ["Identified as", "Pleiades"]);
    $("candTable").tHead.innerHTML = "<tr>" + head.map(thCell).join("") + "</tr>";
    $("candTable").tBodies[0].innerHTML = rows.map((r) => {
      const where = isEmpire() ? `${esc(regionName(r.region))} · ${esc(r.province)}` : esc(r.province);
      const ident = r.identified ? `${esc(r.identification)}${r.ident_confidence ? ` <small class="opt">(${esc(r.ident_confidence)})</small>` : ""}` : '<span class="no">not identified</span>';
      const ple = r.pleiades_url ? `<a href="${esc(r.pleiades_url)}" target="_blank" rel="noopener">${esc(r.pleiades)}</a>` : "–";
      return `<tr><td class="num">${r.rank}</td><td>${esc(r.name)} <small class="opt">${esc(r.catalogue_id)}</small></td><td>${where}</td><td>${esc(r.feature_type)}</td>` +
        `<td class="num">${esc(r.ptol_lon_text)}°</td><td class="num">${esc(r.ptol_lat_text)}°</td>` +
        `<td class="num">${fmt(r.pred_lat, 3)}, ${fmt(r.pred_lon, 3)}</td><td class="num">${fmt(r.distance_km, 1)} km</td>` +
        (P ? `<td class="num">${fmt(r.d_sigma, 2)}</td><td class="num">${fmt(r.P, 3)}</td>${yn(r.in1)}${yn(r.in90)}`
          : `<td class="num">${fmt(r.d_over_r90, 2)}</td><td class="num">${Number.isNaN(r.level) ? "&gt; 99 %" : pct(r.level)}</td>${yn(r.in80)}${yn(r.in90)}`) +
        `<td class="wrap">${ident}</td><td>${ple}</td></tr>`;
    }).join("");
  }

  function renderInverse() {
    const inv = state.modern.inv;
    const head = ["Method (map part)", isEmpire() ? "Region · province" : "Province", "Ptolemy lon", "Ptolemy lat", "Decimal", "± lon (90 %)", "± lat (90 %)", "Ellipse semi-axes", "Tilt"];
    $("invTable").tHead.innerHTML = "<tr>" + head.map(thCell).join("") + "</tr>";
    $("invTable").tBodies[0].innerHTML = inv.map((r) => {
      const c = colorFor(r.method);
      const lbl = r.paper ? methodName(r.method) : calc.methodLabel(r.method).replace(/ \+ terrain prior$/, "");
      return `<tr><td><span class="dot" style="background:${c}"></span>${esc(lbl)}</td><td>${esc(calc.whereText(r.region, r.province))}</td>` +
        `<td class="num">${esc(r.ptol_lon_text)}°</td><td class="num">${esc(r.ptol_lat_text)}°</td>` +
        `<td class="num">${fmt(r.ptol_lon, 3)}, ${fmt(r.ptol_lat, 3)}</td><td class="num">±${fmt(r.pm_lon, 2)}°</td><td class="num">±${fmt(r.pm_lat, 2)}°</td>` +
        `<td class="num">${fmt(r.semi_major, 2)}° × ${fmt(r.semi_minor, 2)}°</td><td class="num">${fmt(r.angle, 0)}°</td></tr>`;
    }).join("");
    $("invNote").textContent = ($("invProvince").value ? "Province chosen by hand. " : "Province by the 5 nearest known sites (modern frame). ") +
      (state.modern.folds && state.modern.folds.length ? `No inverse here for ${state.modern.folds.join(", ")} (the map folds). ` : "") +
      "No terrain prior or kriging (see why below). Methods = those ticked in the advanced options; the paper's maps are inverted with Newton's method and their 90 % region carried back.";
  }

  // ---------------------------------------------------------------- drawing the results
  /** Draws what belongs to the current tab (forward result, or modern site and candidates). */
  function refreshMap(fit) {
    ["out", "fCircles", "cand", "cCircles"].forEach((k) => layers[k].clearLayers());
    const kind = usable();
    if (kind === "forward") drawForward(fit);
    else if (kind) drawCandidates(fit, kind === "finder");
  }

  function drawForward(fit) {
    const { res, known } = state.last;
    const pts = [];
    const rings = [];
    res.slice().sort((a, b) => b.radius_90 - a.radius_90).forEach((r) => {
      const c = colorFor(r.id);
      if (r.paper) {
        // the paper's uncertainty: the zone-wise 1σ ellipse and the 90 % conformal region (q90 σ)
        const pm = calc.paperModel(r.region), r90 = pm.ring(r, r.q90), r1 = pm.ring(r, 1);
        L.polygon(r90, { color: c, weight: 1.5, fillColor: c, fillOpacity: 0.07 }).addTo(layers.fCircles);
        L.polygon(r1, { color: c, weight: 1.5, dashArray: "5 4", fill: false }).addTo(layers.fCircles);
        rings.push(...r90);
        return;
      }
      L.circle([r.lat, r.lon], { radius: r.radius_90 * 1000, color: c, weight: 1.5, fillColor: c, fillOpacity: 0.07 }).addTo(layers.fCircles);
      L.circle([r.lat, r.lon], { radius: r.radius_80 * 1000, color: c, weight: 1.5, dashArray: "5 4", fill: false }).addTo(layers.fCircles);
    });
    res.forEach((r) => {
      const c = colorFor(r.id);
      const tip = r.paper
        ? `<b>${esc(methodName(r.id))}${r.kriging ? " + kriging" : ""}</b><br>${fmt(r.lat, 4)}, ${fmt(r.lon, 4)}<br>1σ ${fmt(r.a_km, 0)} × ${fmt(r.b_km, 0)} km · 90 % ${fmt(r.q90 * r.a_km, 0)} × ${fmt(r.q90 * r.b_km, 0)} km`
        : `<b>${esc(shortLabel(calc.methods[r.id]))}</b><br>${fmt(r.lat, 4)}, ${fmt(r.lon, 4)}<br>±${fmt(r.radius_80, 0)} km (80 %) · ±${fmt(r.radius_90, 0)} km (90 %)`;
      L.circleMarker([r.lat, r.lon], { radius: 7, color: "#fff", weight: 2, fillColor: c, fillOpacity: 1 })
        .bindTooltip(tip)
        .addTo(layers.out);
      pts.push([r.lat, r.lon]);
      if (known) L.polyline([[r.lat, r.lon], [known.lat, known.lon]], { color: c, weight: 2, opacity: 0.8 }).addTo(layers.out);
    });
    if (known) {
      L.marker([known.lat, known.lon], { icon: L.divIcon({ className: "", html: '<div class="star">★</div>', iconSize: [22, 22], iconAnchor: [11, 11] }) })
        .bindTooltip(`Real site: ${esc(known.name)}<br>${fmt(known.lat, 4)}, ${fmt(known.lon, 4)}`, { permanent: false }).addTo(layers.out);
      pts.push([known.lat, known.lon]);
    }
    if (!fit) return;
    const b = L.latLngBounds(pts);
    rings.forEach((pt) => b.extend(pt));
    res.filter((r) => !r.paper).forEach((r) => {
      const dLat = r.radius_80 / 111.32, dLon = dLat / Math.cos((r.lat * Math.PI) / 180);
      b.extend([r.lat - dLat, r.lon - dLon]); b.extend([r.lat + dLat, r.lon + dLon]);
    });
    map.fitBounds(b.pad(0.12), { maxZoom: 9, animate: false });
  }

  function drawCandidates(fit, withRows) {
    const m = state.modern;
    L.marker([m.lat, m.lon], { icon: L.divIcon({ className: "", html: '<div class="star">★</div>', iconSize: [22, 22], iconAnchor: [11, 11] }), zIndexOffset: 1000 })
      .bindTooltip(`Modern site<br>${fmt(m.lat, 4)}, ${fmt(m.lon, 4)}`).addTo(layers.cand);
    const pts = [[m.lat, m.lon]];
    if (withRows) {
      m.rows.slice(0, 5).forEach((r) => {
        const st = { color: "#5b2c83", weight: 1, opacity: 0.55, fillOpacity: 0.015 };
        if (r.paper) {
          const pmr = calc.paperModel(r.region), at = { lat: r.pred_lat, lon: r.pred_lon, sigma: r.sigma };
          L.polygon(pmr.ring(at, r.q90), st).addTo(layers.cCircles);
          if (r.rank === 1) { // the 1σ ellipse of the best entry (dashed), kept in view
            const one = pmr.ring(at, 1, 48);
            L.polygon(one, { color: "#5b2c83", weight: 1.5, opacity: 0.8, dashArray: "5 4", fillOpacity: 0.04 }).addTo(layers.cCircles);
            one.forEach((q) => pts.push(q));
          }
        } else L.circle([r.pred_lat, r.pred_lon], Object.assign({ radius: r.radius_90 * 1000 }, st)).addTo(layers.cCircles);
      });
      m.rows.slice().reverse().forEach((r) => {
        L.polyline([[r.pred_lat, r.pred_lon], [m.lat, m.lon]], { color: "#5b2c83", weight: 1, opacity: r.rank <= 5 ? 0.5 : 0.2, dashArray: "3 3" }).addTo(layers.cand);
        L.marker([r.pred_lat, r.pred_lon], { icon: L.divIcon({ className: "", html: `<div class="rank${r.identified ? " ident" : ""}">${r.rank}</div>`, iconSize: [24, 24], iconAnchor: [12, 12] }) })
          .bindTooltip(`<b>${r.rank}. ${esc(r.name)}</b> (${esc(r.catalogue_id)})<br>Ptolemy ${esc(r.ptol_lon_text)}°, ${esc(r.ptol_lat_text)}°<br>` +
            `${fmt(r.distance_km, 0)} km · ${r.paper ? `d = ${fmt(r.d_sigma, 2)} σ, P = ${fmt(r.P, 2)}` : `level ${Number.isNaN(r.level) ? "> 99 %" : pct(r.level)}`}<br>${r.identified ? "identified as " + esc(r.identification) : "not identified"}`, { className: "tip" })
          .addTo(layers.cand);
        if (r.rank <= 5) pts.push([r.pred_lat, r.pred_lon]);
      });
    }
    if (fit) map.fitBounds(L.latLngBounds(pts).pad(withRows ? 0.25 : 0), { maxZoom: withRows ? 9 : 8, animate: false });
  }

  function clearFinder(silent) {
    state.modern = null;
    ["mlat", "mlon"].forEach((id) => { $(id).value = ""; $(id).classList.remove("bad"); });
    $("candTable").tHead.innerHTML = ""; $("candTable").tBodies[0].innerHTML = "";
    $("invTable").tHead.innerHTML = ""; $("invTable").tBodies[0].innerHTML = ""; $("invNote").textContent = "";
    showMsg("");
    if (silent !== true) { renderAnswer(); refreshMap(); renderLegend(); writeHash(); updatePrompt(); }
  }

  // ---------------------------------------------------------------- under the answer: share, ask an LLM, download
  function flash(text) {
    $("actionStatus").textContent = text;
    setTimeout(() => ($("actionStatus").textContent = ""), 2800);
  }
  function share() {
    writeHash();
    (navigator.clipboard ? navigator.clipboard.writeText(location.href) : Promise.reject()).then(
      () => flash("Link copied."), () => flash("Copy not available: copy the address bar."));
  }
  function activeTableId() { return { forward: "table", finder: "candTable", inverse: "invTable" }[state.tab]; }
  function downloadTable() {
    const t = $(activeTableId());
    const rows = Array.from(t.rows).map((r) => Array.from(r.cells).map((c) => c.textContent.trim().replace(/\s+/g, " ")).join("\t")).join("\n");
    const a = document.createElement("a");
    a.href = URL.createObjectURL(new Blob([rows + "\n"], { type: "text/tab-separated-values;charset=utf-8" }));
    a.download = `ptolemy_${state.tab}_${mode}.tsv`;
    document.body.appendChild(a); a.click(); a.remove();
    setTimeout(() => URL.revokeObjectURL(a.href), 1000);
    flash("Table downloaded.");
  }
  function toggleLlm() {
    const open = $("llm").hidden;
    $("llm").hidden = !open;
    $("llmBtn").setAttribute("aria-expanded", String(open));
    if (open) { updatePrompt(); $("llm").scrollIntoView({ behavior: "smooth", block: "nearest" }); }
  }

  // ---------------------------------------------------------------- ask an LLM
  function promptQuery() {
    const q = { question: $("llmQuestion").value.trim(), kriging: $("useKriging").checked };
    const L0 = state.last, M = state.modern;
    if (state.tab === "forward") {
      if (L0) {
        Object.assign(q, { ptolemy: [L0.lon, L0.lat], methods: L0.ids, prior: $("usePrior").checked, name: L0.name, forwardOpts: L0.opts, forwardResults: L0.res });
        if (L0.known) q.skipKnown = state.known;
        const hand = isEmpire() ? L0.opts.region || L0.opts.province : L0.opts.province && !L0.known;
        if (L0.known) q.how = "given: the known place's own " + (isEmpire() ? "region and province" : "province");
        else if (hand) q.how = "chosen by hand";
      }
    } else if (M) {
      Object.assign(q, { modern: [M.lat, M.lon], candidateMethod: M.method, n: M.n, types: M.types, inverseOpts: M.inverseOpts,
        methods: selectedMethods().length ? selectedMethods() : undefined });
    }
    return q;
  }
  /**
   * The prompt follows the method on screen: the paper's (ellipses, d and P) when a paper method is
   * ticked (forward) or chosen for the finder, otherwise the circle methods (as before).
   */
  function currentPrompt() {
    const q = promptQuery();
    if (!q.ptolemy && !q.modern) return "";
    const ids = q.methods || [];
    const paper = state.tab === "forward" ? ids.some(isPaper) : isPaper(q.candidateMethod);
    if (paper) {
      const pq = Object.assign({}, q, { methods: ids.filter(isPaper) });
      if (!pq.methods.length) pq.methods = ["paper1"];
      return PtolemyCalc.buildPrompt(calc.paperPromptContext(pq));
    }
    const other = ids.filter((id) => !isPaper(id));
    return calc.llmPrompt(Object.assign({}, q, { methods: other.length ? other : undefined }));
  }
  function updatePrompt() {
    if (!calc || !calc.catalogue) return;
    const text = currentPrompt(), links = text ? PtolemyCalc.promptLinks(text) : {};
    $("llmCopy").disabled = !text;
    $("llmPreview").textContent = text || "Answer a question first (the prompt is built from the result on screen).";
    $("llmSize").textContent = text ? `(${thousands(text.length)} characters)` : "";
    [["llmChatgpt", links.chatgpt], ["llmClaude", links.claude]].forEach(([id, url]) => {
      $(id).hidden = !url; if (url) $(id).href = url; else $(id).removeAttribute("href");
    });
    $("llmStatus").textContent = text && !links.chatgpt
      ? "Too long for a prefilled link: copy it and paste it in the chat (a top 5 is short enough)." : "";
  }
  function copyPrompt() {
    const text = currentPrompt();
    if (!text) return;
    (navigator.clipboard ? navigator.clipboard.writeText(text) : Promise.reject()).then(
      () => ($("llmStatus").textContent = "Prompt copied: paste it in any chat assistant."),
      () => { $("llmDetails").open = true; $("llmStatus").textContent = "Copy not available; select the preview below and copy by hand."; });
    setTimeout(updatePrompt, 3500);
  }

  // ---------------------------------------------------------------- shareable link
  function writeHash() {
    if (!calc) return;
    const p = new URLSearchParams();
    if (state.tab !== "forward") p.set("tab", state.tab);
    if (mode !== "h98") p.set("mode", mode);
    if (state.last) {
      p.set("lon", $("lon").value); p.set("lat", $("lat").value);
      if (state.last.ids.join(",") !== "paper1") p.set("m", state.last.ids.join(","));
    } else if (selectedMethods().join(",") !== "paper1" && selectedMethods().length) p.set("m", selectedMethods().join(","));
    if ($("useKriging").checked) p.set("k", "1");
    if (state.modern) {
      p.set("mlat", $("mlat").value); p.set("mlon", $("mlon").value);
      if ($("finderMethod").value !== "paper1") p.set("fm", $("finderMethod").value);
      if ($("finderN").value !== "5") p.set("n", $("finderN").value);
      if ($("finderSpace").value !== "sites") p.set("space", $("finderSpace").value);
      if ($("invProvince").value) p.set("iprov", $("invProvince").value);
    }
    if (isEmpire()) {
      if ($("region").value) p.set("region", $("region").value);
      if ($("eprovince").value) p.set("province", $("eprovince").value);
    }
    if (state.last && state.known !== null) p.set("place", calc.places[state.known].name);
    else if (state.last && $("name").value.trim()) p.set("name", $("name").value.trim());
    if (confLevel() !== 90) p.set("cl", String(confLevel()));
    if (map.hasLayer(layers.zones)) p.set("zones", "1");
    if (map.hasLayer(layers.grid)) { p.set("grid", "1"); if ($("gridStep").value !== "1") p.set("gs", $("gridStep").value); }
    history.replaceState(null, "", [...p.keys()].length ? "#" + p.toString() : location.pathname);
  }
  function fromHash() {
    const p = new URLSearchParams(location.hash.slice(1));
    let tab = p.get("tab");
    if (!TABS.includes(tab)) tab = p.has("mlat") && !p.has("lon") ? "finder" : "forward";
    state.tab = tab;
    if (p.get("cl") === "80") $("confLevel").value = "80";
    if (p.get("k") === "1") $("useKriging").checked = true;
    if (p.get("zones") === "1") map.addLayer(layers.zones);
    if (p.get("gs") === "0.5") $("gridStep").value = "0.5";
    if (p.get("grid") === "1") map.addLayer(layers.grid);
    if (p.has("m")) {
      const want = p.get("m").split(",");
      document.querySelectorAll("input[name=method]").forEach((x) => (x.checked = want.includes(x.value)));
      if (want.some((id) => id !== "paper1")) document.querySelector("#methods details.others").open = true;
    }
    setTab(tab, { silent: true });
    if (p.has("mlat") && p.has("mlon")) {
      $("mlat").value = p.get("mlat"); $("mlon").value = p.get("mlon");
      if (p.get("fm")) $("finderMethod").value = p.get("fm");
      if (p.get("n")) $("finderN").value = p.get("n");
      if (p.get("space")) $("finderSpace").value = p.get("space");
      if (p.get("iprov")) $("invProvince").value = p.get("iprov");
      runModern();
    }
    if (p.has("place")) return loadKnown(p.get("place"));
    if (p.has("lon") && p.has("lat")) {
      $("lon").value = p.get("lon"); $("lat").value = p.get("lat"); $("name").value = p.get("name") || "";
      if (isEmpire() && p.get("region")) { $("region").value = p.get("region"); fillProvinces(); }
      if (isEmpire() && p.get("province")) $("eprovince").value = p.get("province");
      run();
    }
  }

  window.addEventListener("DOMContentLoaded", init);
})();
