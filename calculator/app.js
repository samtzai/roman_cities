/* Ptolemy calculator UI. Arithmetic lives in calc.js (same as src/calculator.py). */
(function () {
  "use strict";
  const COLORS = { baseline: "#e67e22", reference: "#2a7ab0", best: "#1a9850" };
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
  // Hispania (the paper) and the Roman Empire (13 regions) share this page; each mode has its own bundle.
  const MODES = {
    hispania: { files: ["models.json", "prior_grid.bin", "candidates.json"], home: [40.0, -4.0, 6], n: 241, data: null },
    empire: { files: ["empire/models.json", "empire/prior_grids.bin", "empire/candidates.json"], home: [38.0, 15.0, 4], n: 2187, data: null },
  };
  let mode = "hispania";
  const EMP_NAME = { global: "One map for the empire", region: "One map per region", province_pooled: "Per province, pooled" };
  const isEmpire = () => mode === "empire";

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
    const [rm, rg, rc] = await Promise.all(M.files.map((f) => fetch(f)));
    if (!rm.ok || !rg.ok || !rc.ok) throw new Error("HTTP " + rm.status + "/" + rg.status + "/" + rc.status);
    const models = await rm.json(), grid = new Uint8Array(await rg.arrayBuffer()), cands = await rc.json();
    const c = key === "empire" ? new PtolemyCalc.EmpireCalculator(models, grid) : new PtolemyCalc.Calculator(models, grid);
    c.setCatalogue(cands);
    M.data = { models, calc: c, cands };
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
      renderLegend(); writeHash();
    });
    const p = new URLSearchParams(location.hash.slice(1));
    await switchMode(p.get("mode") === "empire" ? "empire" : "hispania", true);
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
    document.querySelectorAll(".only-hispania").forEach((el) => (el.hidden = key !== "hispania"));
    document.querySelectorAll(".only-empire").forEach((el) => (el.hidden = key !== "empire"));
    $("sub").textContent = key === "empire" ? "Roman Empire" : "Roman Hispania";
    document.title = "Ptolemy calculator - " + (key === "empire" ? "Roman Empire" : "Roman Hispania");
    $("known").options[0].textContent = `Load one of the ${thousands(MODES[key].n)} known places…`;
    $("methods").innerHTML = ""; buildMethods(data.models);
    while ($("known").options.length > 1) $("known").remove(1);
    buildKnown(data.models);
    $("examples").innerHTML = key === "empire"
      ? 'Examples: <a href="#" data-ex="Roma">Roma</a> · <a href="#" data-ex="Alexandreia [4.05.09.03]">Alexandria</a> · <a href="#" data-ex="Lugdunum Metropolis">Lugdunum (Lyon)</a> · <a href="#" data-ex="Athenai">Athens</a> · <a href="#" data-ex="Carthago Nova">Carthago Nova</a>'
      : 'Examples: <a href="#" data-ex="TOLETUM">Toletum</a> · <a href="#" data-ex="CORDUBA">Corduba</a> · <a href="#" data-ex="EMERITA AUGUSTA">Emerita</a> · <a href="#" data-ex="TARRACO">Tarraco</a>';
    document.querySelectorAll("[data-ex]").forEach((a) =>
      a.addEventListener("click", (e) => { e.preventDefault(); setTab("forward"); loadKnown(a.dataset.ex); }));
    if (key === "empire") { buildRegionSelect(data.models); fillAbout(data.models); }
    buildFinderControls(data); fillFinderAbout(data);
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
    document.querySelectorAll(".only-hispania").forEach((el) => (el.hidden = el.hidden || mode !== "hispania"));
    document.querySelectorAll(".only-empire").forEach((el) => (el.hidden = mode !== "empire" || el.hidden));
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
    const ids = state.tab === "finder" ? [$("finderMethod").value || "best"] : selectedMethods();
    const unvalidated = methods.filter((m) => ids.includes(m.id) && m.trained_on !== 98);
    const text = isEmpire()
      ? "The Roman Empire models (13 regions) are an extension that the paper has not validated: use their circles as indicative only."
      : unvalidated.length
        ? `The selected method${unvalidated.length > 1 ? "s" : ""} (${unvalidated.map((m) => esc(shortLabel(m))).join("; ")}) ${unvalidated.length > 1 ? "were" : "was"} fitted on the 241 places; only the linear map of the 98 cities is validated in the paper.`
        : "";
    $("validNoticeText").innerHTML = text;
    el.hidden = !text;
  }

  function buildMethods(models) {
    const box = $("methods");
    models.methods.forEach((m, i) => {
      const lab = document.createElement("label");
      lab.className = "method";
      const mae = m.loo_metrics && m.loo_metrics.mae_km;
      lab.innerHTML =
        `<input type="checkbox" name="method" value="${m.id}" ${m.id === "best" ? "checked" : ""}>` +
        `<span class="dot" style="background:${colorOf(m.id, i)}"></span><span>${esc(shortLabel(m))}` +
        `<small>${m.prior ? "+ prior · " : ""}leave-one-out error ${fmt(mae, 1)} km</small></span>`;
      lab.querySelector("input").addEventListener("change", () => {
        if (!selectedMethods().length) { lab.querySelector("input").checked = true; return; } // keep at least one
        $("lon").value && run();
        state.modern && runModern(true);
        drawGrid(); renderLegend(); writeHash(); updateNotice();
      });
      box.appendChild(lab);
    });
  }

  function buildKnown(models) {
    const sel = $("known");
    const byGroup = {};
    const key = (p) => (isEmpire() ? `${(models.regions.find((r) => r.id === p.region) || {}).name || p.region} · ${p.province}` : p.province);
    models.places.forEach((p, i) => (byGroup[key(p)] = byGroup[key(p)] || []).push([p.name, i, p]));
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
    layers.known = L.layerGroup();
    layers.regions = L.layerGroup();
    // the map column follows the height of the input panel (mode switch, advanced options)
    if (window.ResizeObserver) new ResizeObserver(() => map.invalidateSize({ animate: false })).observe($("map"));
  }

  /** Layer control: base maps and the overlays (circles, Ptolemy's grid, known sites, regions). */
  function buildLayerControl() {
    if (layerControl) layerControl.remove();
    const overlays = { "Confidence circles": layers.circles, "Ptolemy's grid": layers.grid };
    overlays[`Known sites (${thousands(MODES[mode].n)})`] = layers.known;
    if (isEmpire()) overlays["Empire regions"] = layers.regions;
    layerControl = L.control.layers(layers.base, overlays, { position: "topright", collapsed: window.innerWidth < 900 }).addTo(map);
  }

  function drawKnownSites() {
    layers.known.clearLayers();
    calc.places.forEach((p) => L.circleMarker([p.lat, p.lon], { radius: 3, weight: 0, fillColor: "#555", fillOpacity: 0.55 })
      .bindTooltip(p.name, { className: "tip" }).addTo(layers.known));
  }

  // ---------------------------------------------------------------- Ptolemy's grid on the map
  /** Methods whose grid is drawn: the one of the finder, or the ticked methods. */
  function gridMethods() {
    if (state.tab === "finder") return [$("finderMethod").value || "best"];
    const ids = selectedMethods();
    return ids.length ? ids : ["best"];
  }
  function cachedGrid(id, step) {
    const k = `${mode}|${id}|${step}`;
    if (!gridCache.has(k)) gridCache.set(k, calc.ptolemyGrid(id, step));
    return gridCache.get(k);
  }
  function drawGrid() {
    layers.grid.clearLayers();
    if (!calc || !map.hasLayer(layers.grid)) return;
    const step = Number($("gridStep").value) || 1, every = isEmpire() ? 10 : PtolemyCalc.GRID.majorEvery;
    gridMethods().forEach((id, k) => {
      const col = colorOf(id, methodIndex(id)), ends = new Map();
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

  // ---------------------------------------------------------------- legend
  function renderLegend() {
    const el = $("legend"), parts = [];
    if (state.tab === "forward" && state.last && !(isEmpire() && !state.last.res[0].modelled)) {
      state.last.res.forEach((r) => parts.push(`<div><i style="background:${colorOf(r.id, methodIndex(r.id))}"></i>${esc(shortLabel(calc.methods[r.id]))}</div>`));
      if (state.last.known) parts.push("<div>★ real site</div>");
      parts.push("<div>solid = 90 % · dashed = 80 %</div>");
    } else if (state.tab === "finder" && state.modern && state.modern.modelled) {
      parts.push('<div>★ modern site</div><div><i style="background:#5b2c83"></i>candidate, not identified</div>' +
        '<div><i style="background:#6b7a89"></i>candidate, identified</div><div>circles = 90 % of the top 5</div>');
    } else if (state.tab === "inverse" && state.modern && state.modern.modelled) parts.push("<div>★ modern site</div>");
    if (map && map.hasLayer(layers.grid)) {
      gridMethods().forEach((id) => parts.push(`<div><i class="ln" style="background:${colorOf(id, methodIndex(id))}"></i>Ptolemy's grid · ${esc(shortLabel(calc.methods[id]))}</div>`));
      parts.push(`<div class="note">grid every ${$("gridStep").value}° · labels in Ptolemy's degrees</div>`);
    }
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
    const res = ids.map((id) => ({ id, ...calc.predict(id, lat, lon, opts) }));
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
        r.loo = known.loo[r.id] ? known.loo[r.id][2] : null;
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
    const L0 = state.last, r = L0.res.find((x) => x.id === "best") || L0.res[0], cl = confLevel();
    const at = `Ptolemy ${PtolemyCalc.ptolemyText(L0.lon)}° E, ${PtolemyCalc.ptolemyText(L0.lat)}° N`;
    const subject = L0.name ? `${esc(nice(L0.name))} (${at})` : `The place at ${at}`;
    const where = isEmpire() ? ` in ${esc(regionName(r.region))} (${esc(r.province)})` : "";
    const text = `${subject} most likely lay at <b>${fmtLat(r.lat)}, ${fmtLon(r.lon)}</b>${where}, within about <b>${fmt(radiusOf(r), 0)} km</b> (${cl} % confidence).`;
    let note = `Method: ${esc(shortLabel(calc.methods[r.id]))}${r.id === "best" ? " (the most accurate)" : ""} · confidence ${r.confidence_level}.`;
    if (L0.res.length > 1) note += ` ${L0.res.length - 1} other method${L0.res.length > 2 ? "s are" : " is"} in the detailed results.`;
    if (L0.known) note += ` ${esc(nice(L0.known.name))} is a known place: the real site is ${fmt(r.err, 0)} km from this position (optimistic, it was used to fit the map; leave-one-out error ${r.loo === null ? "–" : fmt(r.loo, 0) + " km"}).`;
    return [text, note];
  }
  function finderAnswer() {
    const M = state.modern, cl = confLevel();
    if (!M.rows.length) return ["No candidate entry found for this position.", ""];
    const t = M.rows[0], inside = cl === 80 ? t.in80 : t.in90;
    const ident = t.identified ? `identified as ${esc(t.identification)}` : "not identified";
    const text = `The Ptolemy entry that fits ${fmtLat(M.lat)}, ${fmtLon(M.lon)} best is <b>${esc(t.name)}</b> (${esc(t.catalogue_id)}, ${ident}): ` +
      `its predicted position is <b>${fmt(t.distance_km, 0)} km</b> away, ${inside ? "inside" : "outside"} its ${cl} % circle.`;
    const v = calc.catalogue && calc.catalogue.data.validation ? calc.catalogue.data.validation.best.sites : null;
    let note = `${M.rows.length - 1} more candidate${M.rows.length === 2 ? " is" : "s are"} in the table. These are model suggestions, not identifications.`;
    if (v) note += ` In leave-one-out tests the true entry was the first candidate for ${pct(v.top1)} of the known places and among the top 10 for ${pct(v.top10)}.`;
    return [text, note];
  }
  function inverseAnswer() {
    const M = state.modern, r = M.inv.find((x) => x.method === "best") || M.inv[0];
    if (!r) return ["No inverse available for this position.", ""];
    const text = `Ptolemy would have written this place at about <b>${esc(r.ptol_lon_text)}° E, ${esc(r.ptol_lat_text)}° N</b> ` +
      `(± ${fmt(r.pm_lon, 1)}° in longitude and ± ${fmt(r.pm_lat, 1)}° in latitude at 90 % confidence).`;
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
    const head = ["Method", "Latitude", "Longitude", "±80 %", "±90 %", "Confidence", isEmpire() ? "Region · province" : "Province", "Nearest known site"];
    if (known) head.push("Error vs real site", "Leave-one-out error");
    $("table").tHead.innerHTML = "<tr>" + head.map((h) => `<th>${h}</th>`).join("") + "</tr>";
    $("table").tBodies[0].innerHTML = res.map((r) => {
      const m = calc.methods[r.id];
      const c = colorOf(r.id, methodIndex(r.id));
      let row = `<td><span class="dot" style="background:${c}"></span>${esc(shortLabel(m))}${m.prior && $("usePrior").checked ? " + prior" : ""}</td>` +
        `<td class="num">${fmt(r.lat, 5)}</td><td class="num">${fmt(r.lon, 5)}</td>` +
        `<td class="num">${fmt(r.radius_80, 0)} km</td><td class="num">${fmt(r.radius_90, 0)} km</td>` +
        `<td class="lvl-${r.confidence_level}">${r.confidence_level}</td><td>${isEmpire() ? esc(regionName(r.region)) + " · " : ""}${esc(r.province)}</td>` +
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

  // ---------------------------------------------------------------- candidate finder and inverse
  const pct = (x) => (x === null || x === undefined || Number.isNaN(x) ? "–" : (100 * x).toFixed(0) + " %");
  function buildFinderControls(data) {
    $("finderMethod").innerHTML = data.models.methods.map((m) =>
      `<option value="${m.id}" ${m.id === "best" ? "selected" : ""}>${esc(calc.methodLabel(m.id))}</option>`).join("");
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
    const method = $("finderMethod").value || "best", n = Number($("finderN").value), types = $("finderSpace").value;
    const a = calc.assignModern(lat, lon);
    state.modern = { lat, lon, method, n, types, modelled: a.modelled, rows: [], inv: [] };
    $("candTitle").textContent = `${fmt(lat, 4)}, ${fmt(lon, 4)} · ${calc.methodLabel(method)}`;
    if (!a.modelled) {
      showMsg(`Not modelled: ${calc.notModelledText(a)}. No candidates or inverse.`);
      $("candTable").tHead.innerHTML = ""; $("candTable").tBodies[0].innerHTML = "";
      $("invTable").tHead.innerHTML = ""; $("invTable").tBodies[0].innerHTML = ""; $("invNote").textContent = "";
    } else {
      if (!isEmpire() && (lat < 35.5 || lat > 44.5 || lon < -10 || lon > 4.5))
        showMsg("Heads up: this point is outside Hispania; the ranking is an extrapolation.");
      state.modern.rows = calc.findCandidates(lat, lon, method, n, types);
      const io = $("invProvince").value ? { province: $("invProvince").value } : undefined;
      state.modern.inv = calc.inverse(lat, lon, selectedMethods().length ? selectedMethods() : Object.keys(calc.methods), io);
      state.modern.inverseOpts = io;
      renderCandidates(); renderInverse();
    }
    renderAnswer(); refreshMap(noFit !== true); renderLegend(); writeHash(); updatePrompt();
  }

  function renderCandidates() {
    const rows = state.modern.rows;
    const head = ["#", "Ptolemy entry", isEmpire() ? "Region · province" : "Province", "Type", "Ptolemy lon", "Ptolemy lat",
      "Predicted lat, lon", "Distance", "Distance / r90", "Level", "In 80 %", "In 90 %", "Identified as", "Pleiades"];
    $("candTable").tHead.innerHTML = "<tr>" + head.map((h) => `<th>${h}</th>`).join("") + "</tr>";
    $("candTable").tBodies[0].innerHTML = rows.map((r) => {
      const where = isEmpire() ? `${esc(regionName(r.region))} · ${esc(r.province)}` : esc(r.province);
      const ident = r.identified ? `${esc(r.identification)}${r.ident_confidence ? ` <small class="opt">(${esc(r.ident_confidence)})</small>` : ""}` : '<span class="no">not identified</span>';
      const ple = r.pleiades_url ? `<a href="${esc(r.pleiades_url)}" target="_blank" rel="noopener">${esc(r.pleiades)}</a>` : "–";
      return `<tr><td class="num">${r.rank}</td><td>${esc(r.name)} <small class="opt">${esc(r.catalogue_id)}</small></td><td>${where}</td><td>${esc(r.feature_type)}</td>` +
        `<td class="num">${esc(r.ptol_lon_text)}°</td><td class="num">${esc(r.ptol_lat_text)}°</td>` +
        `<td class="num">${fmt(r.pred_lat, 3)}, ${fmt(r.pred_lon, 3)}</td><td class="num">${fmt(r.distance_km, 1)} km</td>` +
        `<td class="num">${fmt(r.d_over_r90, 2)}</td><td class="num">${Number.isNaN(r.level) ? "&gt; 99 %" : pct(r.level)}</td>` +
        `<td class="${r.in80 ? "yes" : "no"}">${r.in80 ? "yes" : "no"}</td><td class="${r.in90 ? "yes" : "no"}">${r.in90 ? "yes" : "no"}</td>` +
        `<td class="wrap">${ident}</td><td>${ple}</td></tr>`;
    }).join("");
  }

  function renderInverse() {
    const inv = state.modern.inv;
    const head = ["Method (affine part)", isEmpire() ? "Region · province" : "Province", "Ptolemy lon", "Ptolemy lat", "Decimal", "± lon (90 %)", "± lat (90 %)", "Ellipse semi-axes", "Tilt"];
    $("invTable").tHead.innerHTML = "<tr>" + head.map((h) => `<th>${h}</th>`).join("") + "</tr>";
    $("invTable").tBodies[0].innerHTML = inv.map((r) => {
      const c = colorOf(r.method, calc.models.methods.findIndex((x) => x.id === r.method));
      const lbl = calc.methodLabel(r.method).replace(/ \+ terrain prior$/, "");
      return `<tr><td><span class="dot" style="background:${c}"></span>${esc(lbl)}</td><td>${esc(calc.whereText(r.region, r.province))}</td>` +
        `<td class="num">${esc(r.ptol_lon_text)}°</td><td class="num">${esc(r.ptol_lat_text)}°</td>` +
        `<td class="num">${fmt(r.ptol_lon, 3)}, ${fmt(r.ptol_lat, 3)}</td><td class="num">±${fmt(r.pm_lon, 2)}°</td><td class="num">±${fmt(r.pm_lat, 2)}°</td>` +
        `<td class="num">${fmt(r.semi_major, 2)}° × ${fmt(r.semi_minor, 2)}°</td><td class="num">${fmt(r.angle, 0)}°</td></tr>`;
    }).join("");
    $("invNote").textContent = ($("invProvince").value ? "Province chosen by hand. " : "Province by the 5 nearest known sites (modern frame). ") +
      "No terrain prior (see why below). Methods = those ticked in the advanced options.";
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
    res.slice().sort((a, b) => b.radius_90 - a.radius_90).forEach((r) => {
      const c = colorOf(r.id, methodIndex(r.id));
      L.circle([r.lat, r.lon], { radius: r.radius_90 * 1000, color: c, weight: 1.5, fillColor: c, fillOpacity: 0.07 }).addTo(layers.fCircles);
      L.circle([r.lat, r.lon], { radius: r.radius_80 * 1000, color: c, weight: 1.5, dashArray: "5 4", fill: false }).addTo(layers.fCircles);
    });
    res.forEach((r) => {
      const m = calc.methods[r.id];
      const c = colorOf(r.id, methodIndex(r.id));
      L.circleMarker([r.lat, r.lon], { radius: 7, color: "#fff", weight: 2, fillColor: c, fillOpacity: 1 })
        .bindTooltip(`<b>${esc(shortLabel(m))}</b><br>${fmt(r.lat, 4)}, ${fmt(r.lon, 4)}<br>±${fmt(r.radius_80, 0)} km (80 %) · ±${fmt(r.radius_90, 0)} km (90 %)`)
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
    res.forEach((r) => {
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
        L.circle([r.pred_lat, r.pred_lon], { radius: r.radius_90 * 1000, color: "#5b2c83", weight: 1, opacity: 0.55, fillOpacity: 0.015 }).addTo(layers.cCircles);
      });
      m.rows.slice().reverse().forEach((r) => {
        L.polyline([[r.pred_lat, r.pred_lon], [m.lat, m.lon]], { color: "#5b2c83", weight: 1, opacity: r.rank <= 5 ? 0.5 : 0.2, dashArray: "3 3" }).addTo(layers.cand);
        L.marker([r.pred_lat, r.pred_lon], { icon: L.divIcon({ className: "", html: `<div class="rank${r.identified ? " ident" : ""}">${r.rank}</div>`, iconSize: [24, 24], iconAnchor: [12, 12] }) })
          .bindTooltip(`<b>${r.rank}. ${esc(r.name)}</b> (${esc(r.catalogue_id)})<br>Ptolemy ${esc(r.ptol_lon_text)}°, ${esc(r.ptol_lat_text)}°<br>` +
            `${fmt(r.distance_km, 0)} km · level ${Number.isNaN(r.level) ? "> 99 %" : pct(r.level)}<br>${r.identified ? "identified as " + esc(r.identification) : "not identified"}`, { className: "tip" })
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
    const q = { question: $("llmQuestion").value.trim() };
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
  function currentPrompt() {
    const q = promptQuery();
    if (!q.ptolemy && !q.modern) return "";
    return calc.llmPrompt(q);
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
    if (isEmpire()) p.set("mode", "empire");
    if (state.last) {
      p.set("lon", $("lon").value); p.set("lat", $("lat").value);
      if (state.last.ids.join(",") !== "best") p.set("m", state.last.ids.join(","));
    } else if (selectedMethods().join(",") !== "best" && selectedMethods().length) p.set("m", selectedMethods().join(","));
    if (state.modern) {
      p.set("mlat", $("mlat").value); p.set("mlon", $("mlon").value);
      if ($("finderMethod").value !== "best") p.set("fm", $("finderMethod").value);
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
    if (map.hasLayer(layers.grid)) { p.set("grid", "1"); if ($("gridStep").value !== "1") p.set("gs", $("gridStep").value); }
    history.replaceState(null, "", [...p.keys()].length ? "#" + p.toString() : location.pathname);
  }
  function fromHash() {
    const p = new URLSearchParams(location.hash.slice(1));
    let tab = p.get("tab");
    if (!TABS.includes(tab)) tab = p.has("mlat") && !p.has("lon") ? "finder" : "forward";
    state.tab = tab;
    if (p.get("cl") === "80") $("confLevel").value = "80";
    if (p.get("gs") === "0.5") $("gridStep").value = "0.5";
    if (p.get("grid") === "1") map.addLayer(layers.grid);
    if (p.has("m")) {
      const want = p.get("m").split(",");
      document.querySelectorAll("input[name=method]").forEach((x) => (x.checked = want.includes(x.value)));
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
