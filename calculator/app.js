/* Ptolemy calculator UI. Arithmetic lives in calc.js (same as src/calculator.py). */
(function () {
  "use strict";
  const COLORS = { baseline: "#e67e22", reference: "#2a7ab0", best: "#1a9850" };
  const FALLBACK = ["#8e44ad", "#c0392b", "#16a085"];
  const $ = (id) => document.getElementById(id);
  const fmt = (x, d) => (x === null || x === undefined || Number.isNaN(x) ? "–" : x.toFixed(d));
  const esc = (s) => String(s).replace(/[&<>"]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" })[c]);

  let calc = null, map = null, layers = {}, state = { known: null }, knownLayer = null;
  // Hispania (the paper) and the Roman Empire (13 regions) share this page; each mode has its own bundle.
  const MODES = {
    hispania: { files: ["models.json", "prior_grid.bin"], home: [40.0, -4.0, 6], n: 241, data: null },
    empire: { files: ["empire/models.json", "empire/prior_grids.bin"], home: [38.0, 15.0, 4], n: 2187, data: null },
  };
  let mode = "hispania";
  const EMP_NAME = { global: "One map for the empire", region: "One map per region", province_pooled: "Per province, pooled" };
  const isEmpire = () => mode === "empire";

  const colorOf = (id, i) => COLORS[id] || FALLBACK[i % FALLBACK.length];
  const shortLabel = (m) => {
    if (isEmpire()) return (EMP_NAME[m.cell.model] || m.label) + (m.prior ? " + prior" : "");
    const t = m.label.replace(/ \+ terrain prior$/, ""); return t[0].toUpperCase() + t.slice(1);
  };
  const regionName = (id) => (calc.regions && calc.regions[id] ? calc.regions[id].name : id);
  const thousands = (n) => String(n).replace(/\B(?=(\d{3})+(?!\d))/g, "\u202f");

  function showMsg(text) { const el = $("msg"); el.textContent = text || ""; el.hidden = !text; }

  // ---------------------------------------------------------------- setup
  async function loadBundle(key) {
    const M = MODES[key];
    if (M.data) return M.data;
    const [rm, rg] = await Promise.all(M.files.map((f) => fetch(f)));
    if (!rm.ok || !rg.ok) throw new Error("HTTP " + rm.status + "/" + rg.status);
    const models = await rm.json(), grid = new Uint8Array(await rg.arrayBuffer());
    M.data = { models, calc: key === "empire" ? new PtolemyCalc.EmpireCalculator(models, grid) : new PtolemyCalc.Calculator(models, grid) };
    return M.data;
  }

  async function init() {
    buildMap();
    $("form").addEventListener("submit", (e) => { e.preventDefault(); run(); });
    $("clear").addEventListener("click", () => clearAll());
    $("known").addEventListener("change", onKnown);
    $("showKnown").addEventListener("change", drawKnownSites);
    $("showRegions").addEventListener("change", drawRegions);
    $("copy").addEventListener("click", copyTable);
    document.querySelectorAll("[data-copy]").forEach((b) => b.addEventListener("click", copyBib));
    document.querySelectorAll("[data-mode]").forEach((b) => b.addEventListener("click", () => switchMode(b.dataset.mode)));
    ["lon", "lat"].forEach((id) => $(id).addEventListener("input", () => { state.known = null; $("known").value = ""; detect(); }));
    $("usePrior").addEventListener("change", () => $("lon").value && run());
    $("region").addEventListener("change", () => { fillProvinces(); detect(); $("lon").value && run(); });
    $("eprovince").addEventListener("change", () => { detect(); $("lon").value && run(); });
    const want = new URLSearchParams(location.hash.slice(1)).get("mode");
    await switchMode(want === "empire" ? "empire" : "hispania", true);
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
    $("showKnownText").textContent = `Show the ${thousands(MODES[key].n)} known sites on the map`;
    $("known").options[0].textContent = `Load one of the ${thousands(MODES[key].n)} known places…`;
    $("methods").innerHTML = ""; buildMethods(data.models);
    while ($("known").options.length > 1) $("known").remove(1);
    buildKnown(data.models);
    $("examples").innerHTML = key === "empire"
      ? 'Examples: <a href="#" data-ex="Roma">Roma</a> · <a href="#" data-ex="Alexandreia [4.05.09.03]">Alexandria</a> · <a href="#" data-ex="Lugdunum Metropolis">Lugdunum (Lyon)</a> · <a href="#" data-ex="Athenai">Athens</a> · <a href="#" data-ex="Carthago Nova">Carthago Nova</a>'
      : 'Examples: <a href="#" data-ex="TOLETUM">Toletum</a> · <a href="#" data-ex="CORDUBA">Corduba</a> · <a href="#" data-ex="EMERITA AUGUSTA">Emerita</a> · <a href="#" data-ex="TARRACO">Tarraco</a>';
    document.querySelectorAll("[data-ex]").forEach((a) =>
      a.addEventListener("click", (e) => { e.preventDefault(); loadKnown(a.dataset.ex); }));
    if (key === "empire") { buildRegionSelect(data.models); fillAbout(data.models); }
    layers.known.clearLayers(); layers.regions.clearLayers();
    $("showKnown").checked = false; map.removeLayer(layers.known);
    drawRegions();
    if (!first) { clearAll(true); const h = MODES[key].home; map.setView([h[0], h[1]], h[2]); }
    else { const h = MODES[key].home; map.setView([h[0], h[1]], h[2]); }
    if (!first) history.replaceState(null, "", key === "empire" ? "#mode=empire" : location.pathname);
  }

  function buildMethods(models) {
    const box = $("methods");
    models.methods.forEach((m, i) => {
      const lab = document.createElement("label");
      lab.className = "method";
      const mae = m.loo_metrics && m.loo_metrics.mae_km;
      lab.innerHTML =
        `<input type="checkbox" name="method" value="${m.id}" ${m.id === "baseline" || m.id === "best" ? "checked" : ""}>` +
        `<span class="dot" style="background:${colorOf(m.id, i)}"></span><span>${esc(shortLabel(m))}` +
        `<small>${m.prior ? "+ prior · " : ""}leave-one-out error ${fmt(mae, 1)} km</small></span>`;
      lab.querySelector("input").addEventListener("change", () => $("lon").value && run());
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
    if (!isEmpire() || !$("showRegions").checked) { map.removeLayer(layers.regions); return; }
    calc.models.regions.forEach((r) => {
      const [x0, y0, x1, y1] = r.bbox;
      L.rectangle([[y0, x0], [y1, x1]], { color: "#7a5195", weight: 1, dashArray: "4 3", fillOpacity: 0.03 })
        .bindTooltip(`<b>${esc(r.name)}</b><br>${r.n_places} places · ${r.n_provinces} provinces<br>leave-one-out error ${fmt(r.loo_mae_km, 0)} km (best method)`, { sticky: true, className: "tip" })
        .addTo(layers.regions);
    });
    layers.regions.addTo(map);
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
    map = L.map("map", { zoomControl: true, preferCanvas: true }).setView([40.0, -4.0], 6);
    const osm = L.tileLayer("https://tile.openstreetmap.org/{z}/{x}/{y}.png", {
      maxZoom: 18, attribution: "&copy; OpenStreetMap contributors" });
    const relief = L.tileLayer(
      "https://server.arcgisonline.com/ArcGIS/rest/services/World_Shaded_Relief/MapServer/tile/{z}/{y}/{x}", {
        maxZoom: 13, attribution: "Tiles &copy; Esri" });
    const topo = L.tileLayer("https://{s}.tile.opentopomap.org/{z}/{x}/{y}.png", {
      maxZoom: 17, attribution: "&copy; OpenTopoMap (CC-BY-SA)" });
    osm.addTo(map);
    L.control.layers({ "OpenStreetMap": osm, "Shaded relief": relief, "OpenTopoMap": topo }, null, { position: "topright" }).addTo(map);
    L.control.scale({ metric: true, imperial: false }).addTo(map);
    layers.out = L.layerGroup().addTo(map);
    layers.known = L.layerGroup();
    layers.regions = L.layerGroup();
  }

  function drawKnownSites() {
    layers.known.clearLayers();
    if ($("showKnown").checked) {
      calc.places.forEach((p) => L.circleMarker([p.lat, p.lon], { radius: 3, weight: 0, fillColor: "#555", fillOpacity: 0.55 })
        .bindTooltip(p.name, { className: "tip" }).addTo(layers.known));
      layers.known.addTo(map);
    } else map.removeLayer(layers.known);
  }

  // ---------------------------------------------------------------- known places
  function onKnown() {
    const v = $("known").value;
    if (v !== "") loadKnown(Number(v));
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

  // ---------------------------------------------------------------- run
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
    if (!ids.length) { showMsg("Choose at least one method."); return; }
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
      layers.out.clearLayers(); $("legend").style.display = "none";
      $("table").tHead.innerHTML = ""; $("table").tBodies[0].innerHTML = ""; $("copy").hidden = true; $("resTitle").textContent = "";
      showMsg(`Not modelled: the nearest known places are in ${res[0].region} (${res[0].province}), ${calc.models.reasons[res[0].why] || "not modelled"}. Choose a region by hand to extrapolate, or see the list of regions below.`);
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
    state.last = { lon, lat, res, known, name: $("name").value.trim() };
    draw(); renderTable(); writeHash(lon, lat, ids);
  }

  function draw() {
    const { res, known, name, lon, lat } = state.last;
    layers.out.clearLayers();
    const pts = [];
    const order = res.slice().sort((a, b) => b.radius_90 - a.radius_90);
    order.forEach((r) => {
      const c = colorOf(r.id, calc.models.methods.findIndex((m) => m.id === r.id));
      L.circle([r.lat, r.lon], { radius: r.radius_90 * 1000, color: c, weight: 1.5, fillColor: c, fillOpacity: 0.07 }).addTo(layers.out);
      L.circle([r.lat, r.lon], { radius: r.radius_80 * 1000, color: c, weight: 1.5, dashArray: "5 4", fill: false }).addTo(layers.out);
    });
    res.forEach((r) => {
      const m = calc.methods[r.id];
      const c = colorOf(r.id, calc.models.methods.findIndex((x) => x.id === r.id));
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
    const b = L.latLngBounds(pts);
    res.forEach((r) => {
      const dLat = r.radius_80 / 111.32, dLon = dLat / Math.cos((r.lat * Math.PI) / 180);
      b.extend([r.lat - dLat, r.lon - dLon]); b.extend([r.lat + dLat, r.lon + dLon]);
    });
    map.fitBounds(b.pad(0.12), { maxZoom: 9, animate: false });
    legend(res, known);
  }

  function legend(res, known) {
    const el = $("legend");
    el.style.display = "block";
    el.innerHTML = res.map((r) => `<div><i style="background:${colorOf(r.id, calc.models.methods.findIndex((m) => m.id === r.id))}"></i>${esc(shortLabel(calc.methods[r.id]))}</div>`).join("") +
      (known ? "<div>★ real site</div>" : "") + "<div>solid = 90 % · dashed = 80 %</div>";
  }

  function renderTable() {
    const { res, known, name, lat, lon } = state.last;
    $("resTitle").textContent = (name ? name + " · " : "") + `Ptolemy ${fmt(lon, 4)}, ${fmt(lat, 4)}`;
    const head = ["Method", "Latitude", "Longitude", "±80 %", "±90 %", "Confidence", isEmpire() ? "Region · province" : "Province", "Nearest known site"];
    if (known) head.push("Error vs real site", "Leave-one-out error");
    $("table").tHead.innerHTML = "<tr>" + head.map((h) => `<th>${h}</th>`).join("") + "</tr>";
    $("table").tBodies[0].innerHTML = res.map((r) => {
      const m = calc.methods[r.id];
      const c = colorOf(r.id, calc.models.methods.findIndex((x) => x.id === r.id));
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
    $("copy").hidden = false;
  }

  function copyTable() {
    const rows = Array.from($("table").rows).map((r) => Array.from(r.cells).map((c) => c.textContent.trim()).join("\t")).join("\n");
    (navigator.clipboard ? navigator.clipboard.writeText(rows) : Promise.reject()).then(
      () => ($("copied").textContent = "Copied."), () => ($("copied").textContent = "Copy not available in this browser."));
    setTimeout(() => ($("copied").textContent = ""), 2500);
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
    layers.out.clearLayers(); $("legend").style.display = "none"; showMsg("");
    $("table").tHead.innerHTML = ""; $("table").tBodies[0].innerHTML = ""; $("resTitle").textContent = "";
    $("knownNote").hidden = true; $("copy").hidden = true; history.replaceState(null, "", location.pathname);
    if (keepView !== true) { const h = MODES[mode].home; map.setView([h[0], h[1]], h[2]); }
  }

  // ---------------------------------------------------------------- shareable link
  function writeHash(lon, lat, ids) {
    const p = new URLSearchParams({ lon: $("lon").value, lat: $("lat").value, m: ids.join(",") });
    if (isEmpire()) {
      p.set("mode", "empire");
      if ($("region").value) p.set("region", $("region").value);
      if ($("eprovince").value) p.set("province", $("eprovince").value);
    }
    if (state.known !== null) p.set("place", calc.places[state.known].name);
    else if ($("name").value.trim()) p.set("name", $("name").value.trim());
    history.replaceState(null, "", "#" + p.toString());
  }
  function fromHash() {
    const p = new URLSearchParams(location.hash.slice(1));
    if (p.has("m")) {
      const want = p.get("m").split(",");
      document.querySelectorAll("input[name=method]").forEach((x) => (x.checked = want.includes(x.value)));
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
