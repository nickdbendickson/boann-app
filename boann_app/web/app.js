"use strict";
// Boann app page: plain JavaScript, no libraries. The map is a canvas in the DEM's own
// projected coordinates (metres), drawn over a hillshade of the DEM.

const $ = (id) => document.getElementById(id);
const S = { info: null, studies: [], cur: null, step: "terrain", tool: null, results: null,
            layer: "depth", poll: null, terrainImg: null, layerImg: null, layerKey: null,
            view: null, drag: null, findings: null, wsImg: null, line: null,
            units: localStorage.getItem("boann.units") ?? "m",
            base: { src: localStorage.getItem("boann.basemap") ?? "topo", tiles: [], imgs: new Map(), key: "", note: "" } };

async function api(method, path, body, raw) {
  const opt = { method, credentials: "same-origin", headers: {} };
  if (raw) { opt.body = raw.body; opt.headers["Content-Type"] = "application/octet-stream";
             opt.headers["X-Filename"] = encodeURIComponent(raw.name); }
  else if (body !== undefined) { opt.body = JSON.stringify(body); opt.headers["Content-Type"] = "application/json"; }
  const r = await fetch("/api/" + path, opt);
  const ct = r.headers.get("Content-Type") || "";
  const data = ct.startsWith("application/json") ? await r.json() : await r.text();
  if (!r.ok) throw new Error((data && data.error) || ("HTTP " + r.status));
  return data;
}
function esc(s) { return String(s ?? "").replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c])); }
function fmt(v, d = 2) { return v == null || !isFinite(v) ? "-" : Number(v).toLocaleString(undefined, { maximumFractionDigits: d }); }
function toast(msg) { $("saveState").textContent = msg; clearTimeout(toast.t); toast.t = setTimeout(() => ($("saveState").textContent = ""), 4000); }
function fail(e) { alert(e.message || e); }

// ------------------------------------------------------------------ start
async function start() {
  try {
    S.info = await api("GET", "info");
    $("appver").textContent = "app " + S.info.app + (S.info.boann ? " · engine " + S.info.boann : "");
    $("device").textContent = S.info.error ? "Boann engine not found: " + S.info.error :
      (S.info.device || "") + (S.info.pin_note ? " · " + S.info.pin_note : "");
    $("workspace").textContent = "Studies folder: " + S.info.workspace;
    // Up to Boann 11 the DG2 solver used a reconstruction that had to be rewritten clean-room;
    // Boann 12.0.0 did that rewrite. A public build still leaves DG2 out until that is signed
    // off: hide what is not here
    if (S.info.solvers) for (const o of $("solver").options)
      if (o.value && !S.info.solvers.includes(o.value)) o.remove();
  } catch (e) { $("device").textContent = e.message; }
  await loadStudies();
  if (S.studies.length) openStudy(S.studies[0].id);
}

async function loadStudies() {
  S.studies = await api("GET", "studies");
  $("studies").innerHTML = S.studies.map((s) => `<li data-id="${esc(s.id)}" class="${S.cur && S.cur.id === s.id ? "on" : ""}">${esc(s.name)}${s.results ? '<span class="tag">results</span>' : ""}</li>`).join("");
}
$("studies").onclick = (ev) => { const li = ev.target.closest("li"); if (li) openStudy(li.dataset.id); };
$("newStudy").onclick = async () => {
  const name = prompt("Name of the new study", "New study");
  if (!name) return;
  try { const r = await api("POST", "studies", { name }); await loadStudies(); openStudy(r.id, "terrain"); } catch (e) { fail(e); }
};

async function openStudy(id, step) {
  stopPoll();
  S.cur = await api("GET", "study/" + id);
  S.results = null; S.layerImg = null; S.layerKey = null; S.terrainImg = null; S.view = null; S.findings = null;
  $("empty").hidden = true; $("studyView").hidden = false;
  $("studyName").value = S.cur.cfg.name;
  await loadTerrain();
  await loadWatershed(); await loadMesh();
  fillForms();
  await loadStudies();
  const st = await api("GET", "study/" + id + "/run");
  if (["running", "starting", "cancelling"].includes(st.state)) { showStep("run"); startPoll(); }
  else showStep(step || (S.studies.find((s) => s.id === id)?.results ? "results" : (S.cur.dem ? "area" : "terrain")));
}

async function loadWatershed() {
  S.wsImg = null;
  if (!S.cur || !S.cur.cfg.watershed) return;
  const img = new Image();
  img.src = "/api/study/" + S.cur.id + "/watershed.png?" + Date.now();
  await img.decode().catch(() => {});
  S.wsImg = img;
}

async function loadTerrain() {
  if (!S.cur.dem || S.cur.dem.error) { draw(); return; }
  const img = new Image();
  img.src = "/api/study/" + S.cur.id + "/terrain.png?" + Date.now();
  await img.decode().catch(() => {});
  S.terrainImg = img;
  fit();
}

// ------------------------------------------------------------------ saving
let saveTimer = null, pending = {};
function change(obj, now) {
  Object.assign(pending, obj);
  clearTimeout(saveTimer);
  saveTimer = setTimeout(flush, now ? 0 : 400);
}
async function flush() {
  const body = pending; pending = {};
  if (!Object.keys(body).length) return;
  try {
    S.cur = await api("POST", "study/" + S.cur.id, body);
    toast("Saved");
    S.findings = null;
    refreshNotes(); markSteps(); draw();
    if (body.name) loadStudies();
  } catch (e) { toast(""); fail(e); }
}
$("studyName").onchange = () => change({ name: $("studyName").value }, true);

// ------------------------------------------------------------------ steps
function showStep(step) {
  S.step = step;
  document.querySelectorAll("#steps button").forEach((b) => b.classList.toggle("on", b.dataset.step === step));
  document.querySelectorAll(".step").forEach((d) => d.classList.toggle("on", d.dataset.step === step));
  setTool(null);
  if (step === "run") runChecks();
  if (step === "results") loadResults();
  markSteps();
  draw();
}
$("steps").onclick = (ev) => { const b = ev.target.closest("button"); if (b) showStep(b.dataset.step); };
function markSteps() {
  const c = S.cur && S.cur.cfg; if (!c) return;
  const done = { terrain: !!(S.cur.dem && !S.cur.dem.error), area: !!(S.cur.dem && !S.cur.dem.error),
                 water: c.inflows.length > 0 || !!c.rain || !!(c.losses && c.losses.melt), gauges: c.gauges.length > 0,
                 structures: c.culverts.length + c.bridges.length + (c.breaklines || []).length + (c.structures || []).length > 0,
                 run: !!(S.studies.find((s) => s.id === S.cur.id)?.results), results: false };
  document.querySelectorAll("#steps button").forEach((b) => b.classList.toggle("done", !!done[b.dataset.step]));
}

function fillForms() {
  const c = S.cur.cfg;
  // terrain
  const d = S.cur.dem;
  $("demInfo").innerHTML = !d ? "" : d.error ? `<b>Cannot read the DEM:</b> ${esc(d.error)}` :
    `<b>${esc(d.file)}</b><br>${fmt(d.cols, 0)} x ${fmt(d.rows, 0)} cells of ${fmt(d.dx, 3)} ${esc(d.units || "?")}` +
    `<br>Coordinate system: ${d.epsg ? "EPSG:" + d.epsg : "not given"}` +
    `<br>Area: ${fmt((d.bounds[2] - d.bounds[0]) * unitM() / 1000, 2)} x ${fmt((d.bounds[3] - d.bounds[1]) * unitM() / 1000, 2)} km` +
    (S.cur.cfg.dem_source ? "<br>Source: " + esc(S.cur.cfg.dem_source) : "") +
    (d.units === "ft" || d.units === "ftUS" ? "<br>In feet: the app runs Boann in metres and puts the results back on this grid." : "");
  // area
  $("presets").innerHTML = Object.entries(S.cur.presets).map(([k, p]) =>
    `<div class="preset ${c.preset === k ? "on" : ""}" data-k="${k}"><b>${esc(p.label)}</b><span class="small muted">${esc(p.about)}</span></div>`).join("");
  $("hours").value = c.hours; $("roughness").value = c.roughness;
  $("cell").value = c.cell ?? ""; $("solver").value = c.solver ?? ""; $("zUnits").value = c.z_units || "auto";
  document.querySelectorAll("[data-edge]").forEach((cb) => (cb.checked = c.edges.includes(cb.dataset.edge)));
  $("meshKind").value = c.mesh || "uniform"; $("meshTol").value = String(c.mesh_tol ?? 0.1);
  renderMesh();
  // water
  renderInflows();
  $("rainOn").checked = !!c.rain; $("rainBox").hidden = !c.rain;
  if (c.rain) $("rainSeries").value = c.rain.map((r) => r.join(", ")).join("\n");
  fillLosses();
  renderGauges();
  renderStructures();
  $("lcOn").checked = !!c.landcover; $("lcBox").hidden = !c.landcover;
  const e = c.ensemble;
  $("ensOn").checked = !!(e && e.on);
  $("ensBox").hidden = !(e && e.on);
  $("ensN").value = e && e.nscale ? e.nscale.join(", ") : "";
  $("ensQ").value = e && e.qscale ? e.qscale.join(", ") : "";
  renderWs();
  refreshNotes();
}
function renderMesh() {
  const c = S.cur.cfg, q = c.mesh === "quadtree";
  $("meshBox").hidden = !q; $("meshTolBox").hidden = !q;
  const p = c.mesh_preview;
  $("meshEdit").hidden = !q;
  $("meshEditNote").hidden = !q;
  $("meshPreview").textContent = p && p.hand ? "Rebuild from the ground" : "Preview grid";
  const hand = p && p.hand && p.hand_counts ? `<br>Hand edit, tiles: ` + Object.entries(p.hand_counts).map(([k, v]) => `${esc(k)}: ${fmt(v, 0)}`).join(" · ") : "";
  $("meshInfo").innerHTML = !q ? "" : !p ? "Press Preview grid to build the quadtree and see its cells on the map." :
    (p.cells != null ? `<b>${fmt(p.cells, 0)}</b> cells instead of ${fmt(p.fine_cells, 0)} (${fmt(p.reduction, 2)}x fewer)<br>` +
    Object.entries(p.by_size || {}).map(([k, v]) => `${esc(k)}: ${fmt(v, 0)}`).join(" · ") : "Block map") +
    hand + `<br><span class="small muted">Clear: finest cells; light to dark red: 2x, 4x, 8x.</span>`;
}
async function loadMesh() {
  S.meshImg = null;
  const p = S.cur && S.cur.cfg.mesh_preview; if (!p || S.cur.cfg.mesh !== "quadtree") return;
  const img = new Image(); img.src = "/api/study/" + S.cur.id + "/blocks.png?" + Date.now();
  await img.decode().catch(() => {}); S.meshImg = img;
}
$("meshKind").onchange = () => { S.cur.cfg.mesh = $("meshKind").value; renderMesh(); change({ mesh: $("meshKind").value }, true); };
$("meshTol").onchange = () => change({ mesh_tol: +$("meshTol").value }, true);
$("meshShow").onchange = () => draw();
$("meshEdit").onclick = () => setTool("blocks", "Click a tile to cycle its size: finest, 2x, 4x, 8x");
function factorList(id) {
  return $(id).value.split(/[,;\s]+/).map((s) => s.trim()).filter(Boolean).map(Number);
}
async function saveEnsemble() {
  $("ensBox").hidden = !$("ensOn").checked;
  if (!$("ensOn").checked) { change({ ensemble: null }, true); await flush(); return; }
  if (!$("ensN").value.trim() && !$("ensQ").value.trim()) $("ensN").value = "0.8, 1, 1.2";
  change({ ensemble: { on: true, nscale: factorList("ensN"), qscale: factorList("ensQ") } }, true);
  await flush();
}
$("ensOn").onchange = saveEnsemble;
$("ensN").onchange = saveEnsemble;
$("ensQ").onchange = saveEnsemble;
$("meshPreview").onclick = async () => {
  $("meshInfo").textContent = "Building the quadtree...";
  try { await flush(); S.cur = await api("POST", "study/" + S.cur.id + "/mesh", {}); await loadMesh(); renderMesh(); draw(); }
  catch (e) { renderMesh(); fail(e); }
};
function refreshNotes() {
  const c = S.cur.cfg;
  if (!c.mesh_preview) S.meshImg = null;
  renderMesh();
  document.querySelectorAll(".preset").forEach((p) => p.classList.toggle("on", p.dataset.k === c.preset));
  $("cellNote").innerHTML = S.cur.cell ? `The model runs <b>${esc(S.cur.solver)}</b> on <b>${fmt(S.cur.cell, 2)} m</b> ` + (c.mesh === "quadtree" ? "finest cells (quadtree)" : "cells") +
    (c.area ? ` over the drawn area (${fmt((c.area[2] - c.area[0]) * unitM() / 1000, 2)} x ${fmt((c.area[3] - c.area[1]) * unitM() / 1000, 2)} km).` : " over the whole DEM.") +
    (S.cur.subgrid_r ? ` ${S.cur.solver === "nit" ? "NIT" : "Sub-grid FV"} writes a fine DEM of <b>${fmt(S.cur.dem_cell, 2)} m</b> with factor <b>${S.cur.subgrid_r}</b>.` +
      (S.cur.solver === "subfv" ? " Rain and losses do not run on subfv." : "") : "") : "";
}
const FT = 0.3048;
function conv(v, units) {   // a metre-based value in the display units: [value, units]
  if (v == null || !isFinite(v) || S.units !== "ft") return [v, units];
  if (units === "m") return [v / FT, "ft"];
  if (units === "m/s") return [v / FT, "ft/s"];
  if (units === "m2/s") return [v / FT / FT, "ft2/s"];
  return [v, units];
}
function unitM() { const u = S.cur && S.cur.dem && S.cur.dem.units; return u === "ftUS" ? 1200 / 3937 : u === "ft" ? 0.3048 : 1; }

// terrain inputs
$("demFile").onchange = async () => {
  const files = [...$("demFile").files]; if (!files.length) return;
  // a .prj first, so the grid that follows finds it beside itself
  files.sort((a, b) => (b.name.toLowerCase().endsWith(".prj") ? 1 : 0) - (a.name.toLowerCase().endsWith(".prj") ? 1 : 0));
  const grid = files.find((f) => !f.name.toLowerCase().endsWith(".prj"));
  if (!grid) { fail(new Error("Pick the DEM (.tif or .asc), with its .prj for an .asc")); return; }
  try {
    for (const f of files) {
      toast("Uploading " + f.name + " ...");
      const r = await api("POST", "study/" + S.cur.id + "/dem", undefined, { body: f, name: f.name });
      if (f === grid) S.cur = r;
    }
    await afterDem();
  } catch (e) { fail(e); }
  $("demFile").value = "";
};
$("demPathBtn").onclick = async () => {
  try { S.cur = await api("POST", "study/" + S.cur.id + "/dem", { path: $("demPath").value }); await afterDem(); } catch (e) { fail(e); }
};
async function afterDem() { toast("DEM read"); await loadTerrain(); fillForms(); markSteps(); }

// area inputs
$("presets").onclick = (ev) => { const p = ev.target.closest(".preset"); if (p) { S.cur.cfg.preset = p.dataset.k; change({ preset: p.dataset.k }, true); } };
$("hours").onchange = () => change({ hours: $("hours").value });
$("roughness").onchange = () => change({ roughness: $("roughness").value });
$("cell").onchange = () => change({ cell: $("cell").value || null });
$("solver").onchange = () => change({ solver: $("solver").value || null });
$("zUnits").onchange = () => change({ z_units: $("zUnits").value });
document.querySelectorAll("[data-edge]").forEach((cb) => (cb.onchange = () =>
  change({ edges: [...document.querySelectorAll("[data-edge]")].filter((x) => x.checked).map((x) => x.dataset.edge).join("") })));
$("drawArea").onclick = () => setTool("area", "Drag a box over the area to model");
$("clearArea").onclick = () => change({ area: null }, true);

// 3DEP download
$("dlLat").addEventListener("input", () => {
  const m = $("dlLat").value.match(/^\s*(-?\d+(?:\.\d+)?)\s*[, ]\s*(-?\d+(?:\.\d+)?)\s*$/);
  if (m) { $("dlLat").value = m[1]; $("dlLon").value = m[2]; }
});
$("dlLat").addEventListener("paste", (e) => {
  const t = (e.clipboardData || window.clipboardData).getData("text");
  const m = t.match(/(-?\d+(?:\.\d+)?)\s*[, ]\s*(-?\d+(?:\.\d+)?)/);
  if (m) { e.preventDefault(); $("dlLat").value = m[1]; $("dlLon").value = m[2]; }
});
$("dlBtn").onclick = async () => {
  const body = { lat: +$("dlLat").value, lon: +$("dlLon").value, size_km: +$("dlSize").value, cell: +$("dlCell").value };
  if (!$("dlLat").value || !$("dlLon").value) return fail(new Error("Give the latitude and longitude of the area's centre"));
  if (S.cur.dem && !confirm("Replace this study's DEM? Its area, inflows, gauges, watershed and structures are cleared.")) return;
  $("dlBtn").disabled = true; $("dlNote").textContent = "Downloading from USGS 3DEP...";
  try { S.cur = await api("POST", "study/" + S.cur.id + "/dem3dep", body); await afterDem(); $("dlNote").textContent = ""; }
  catch (e) { $("dlNote").textContent = ""; fail(e); }
  $("dlBtn").disabled = false;
};

// watershed
function renderWs() {
  const ws = S.cur.cfg.watershed;
  $("fitWs").disabled = !ws; $("clearWs").disabled = !ws;
  $("wsInfo").innerHTML = !ws ? "" : `Watershed above the outlet: <b>${ws.area_km2 >= 10 ? fmt(ws.area_km2, 1) : Number(ws.area_km2.toPrecision(3))} km2</b>` +
    (ws.touches_edge ? '<br><b style="color:var(--warn)">It reaches the DEM\'s edge</b>: part of it may be outside the DEM. Get a larger DEM, or add the upstream flow as an inflow.' : "");
}
$("findWs").onclick = () => setTool("outlet", "Click the watershed's outlet, on the stream");
$("fitWs").onclick = () => {
  const ws = S.cur.cfg.watershed; if (!ws) return;
  const b = ws.bbox, d = bounds(), m = 0.05 * Math.max(b[2] - b[0], b[3] - b[1]);
  const box = [Math.max(d[0], b[0] - m), Math.max(d[1], b[1] - m), Math.min(d[2], b[2] + m), Math.min(d[3], b[3] + m)];
  S.cur.cfg.area = box; change({ area: box }, true);
};
$("clearWs").onclick = async () => { try { S.cur = await api("POST", "study/" + S.cur.id + "/watershed", { clear: true }); S.wsImg = null; renderWs(); draw(); } catch (e) { fail(e); } };
async function findWatershed(x, y) {
  $("wsInfo").textContent = "Tracing the watershed...";
  try { await flush(); S.cur = await api("POST", "study/" + S.cur.id + "/watershed", { x, y }); await loadWatershed(); renderWs(); markSteps(); draw(); }
  catch (e) { $("wsInfo").textContent = ""; fail(e); }
}

// land cover
$("lcOn").onchange = () => { $("lcBox").hidden = !$("lcOn").checked; change({ landcover: $("lcOn").checked }, true); };
$("lcPreview").onclick = async () => {
  await flush();
  $("lcTable").innerHTML = "<tr><td>Downloading NLCD land cover...</td></tr>";
  try {
    const r = await api("POST", "study/" + S.cur.id + "/landcover");
    $("lcTable").innerHTML = "<tr><th>Class</th><th>Share</th><th>n</th></tr>" + r.classes.map((c) =>
      `<tr><td>${c.class} ${esc(c.name)}</td><td>${fmt(100 * c.share, 1)}%</td><td>${c.n == null ? "-" :
        `<input type="number" step="0.005" min="0.005" max="1" data-cls="${c.class}" value="${c.n}">`}</td></tr>`).join("");
  } catch (e) { $("lcTable").innerHTML = ""; fail(e); }
};
$("lcTable").onchange = (ev) => {
  const k = ev.target.dataset.cls; if (!k) return;
  const t = { ...(S.cur.cfg.n_table || {}) }; t[k] = +ev.target.value; S.cur.cfg.n_table = t; change({ n_table: t }, true);
};

// culverts and bridges
const INLETS = ["", "box_wingwall_30_75", "box_wingwall_90_15", "box_wingwall_0", "pipe_concrete_square_headwall", "pipe_concrete_groove_headwall",
  "pipe_concrete_groove_projecting", "pipe_cmp_headwall", "pipe_cmp_mitered", "pipe_cmp_projecting"];
function numIn(field, v, label, step) { return `<label>${label}<input type="number" step="${step || "any"}" data-f="${field}" value="${v ?? ""}"></label>`; }
const STRUCT_COL = { weir: "#1565c0", road: "#6a1b9a", gate: "#c62828", pump: "#2e7d32" };
function newStructure(kind, pts, n) {
  const name = kind + (n + 1);
  if (kind === "pump") return { name, kind, pts, on: null, off: null, q: 1, curve: null, radius: null };
  if (kind === "gate") return { name, kind, pts, sill: null, opening: 1, opening_series: null, width: null, cc: null, cs: null, c: null, n: null };
  if (kind === "road") return { name, kind, pts, crest_z: null, c: null, n: null, culvert: null };
  return { name, kind: "weir", pts, crest_z: null, c: null, n: null };
}
function renderStructures() {
  const c = S.cur.cfg;
  $("culvertList").innerHTML = c.culverts.map((q, i) => `<div class="card" data-kind="culverts" data-i="${i}">
    <div class="head"><input value="${esc(q.name)}" data-f="name"><span><button class="small" data-act="move">Redraw</button> <button class="small" data-act="del">Remove</button></span></div>
    <div class="small muted">Culvert, upstream end ${fmt(q.x1, 1)}, ${fmt(q.y1, 1)} to ${fmt(q.x2, 1)}, ${fmt(q.y2, 1)}</div>
    <div class="grid2">
      <label>Shape<select data-f="shape"><option value="pipe" ${q.shape === "pipe" ? "selected" : ""}>pipe</option><option value="box" ${q.shape === "box" ? "selected" : ""}>box</option></select></label>
      ${numIn("barrels", q.barrels, "Barrels", 1)}
      ${q.shape === "box" ? numIn("span", q.span, "Span (m)") : ""}
      ${numIn("rise", q.rise, q.shape === "box" ? "Rise (m)" : "Diameter (m)")}
      ${numIn("inv_up", q.inv_up, "Upstream invert (m)")}
      ${numIn("inv_dn", q.inv_dn, "Downstream invert (m)")}
      ${numIn("n", q.n, "Barrel n (0.013)")}
      <label>Inlet<select data-f="inlet">${INLETS.map((t) => `<option value="${t}" ${q.inlet === t ? "selected" : ""}>${t || "default for the shape"}</option>`).join("")}</select></label>
      <label>Blocked (%)<input type="number" min="0" max="90" step="5" data-f="blocked_pct" value="${q.blocked ? Math.round(q.blocked * 100) : ""}"></label>
      <label>Blockage<select data-f="block_method"><option value="area" ${q.block_method !== "energy" ? "selected" : ""}>sediment on the floor (area)</option><option value="energy" ${q.block_method === "energy" ? "selected" : ""}>debris at the inlet (energy)</option></select></label>
    </div></div>`).join("");
  $("bridgeList").innerHTML = c.bridges.map((b, i) => `<div class="card" data-kind="bridges" data-i="${i}">
    <div class="head"><input value="${esc(b.name)}" data-f="name"><span><button class="small" data-act="move">Redraw</button> <button class="small" data-act="del">Remove</button></span></div>
    <div class="small muted">Bridge, upstream deck edge ${fmt(b.x1, 1)}, ${fmt(b.y1, 1)} to ${fmt(b.x2, 1)}, ${fmt(b.y2, 1)}</div>
    <div class="grid2">
      ${numIn("deck_top", b.deck_top, "Deck top (m)")}
      ${numIn("low_chord", b.low_chord, "Low chord (m)")}
      ${numIn("piers", b.piers, "Piers", 1)}
      ${numIn("pier_width", b.pier_width, "Pier width (m, 0.6)")}
    </div></div>`).join("");
  $("breaklineList").innerHTML = (c.breaklines || []).map((b, i) => `<div class="card" data-kind="breaklines" data-i="${i}">
    <div class="head"><input value="${esc(b.name)}" data-f="name"><span><button class="small" data-act="move">Redraw</button> <button class="small" data-act="del">Remove</button></span></div>
    <div class="small muted">Breakline, ${b.pts.length} points, ${fmt(lineLen(b.pts) * unitM(), 0)} m long</div>
    <div class="grid2">${numIn("crest_z", b.crest_z, "Crest (m, empty = from the DEM)")}</div></div>`).join("");
  $("structureList").innerHTML = (c.structures || []).map((s, i) => `<div class="card" data-kind="structures" data-i="${i}">
    <div class="head"><input value="${esc(s.name)}" data-f="name"><span><button class="small" data-act="move">Redraw</button> <button class="small" data-act="del">Remove</button></span></div>
    <div class="small muted">${esc(s.kind)}, ${s.pts.length} points, ${fmt(lineLen(s.pts) * unitM(), 0)} m</div>
    <div class="grid2">
      ${s.kind === "weir" || s.kind === "road" ? numIn("crest_z", s.crest_z, "Crest (m, empty = from the DEM)") + numIn("c", s.c, "Coefficient (empty = default)") : ""}
      ${s.kind === "road" ? `<label>Culvert it crosses<input data-f="culvert" value="${esc(s.culvert || "")}" placeholder="culvert name, optional"></label>` : ""}
      ${s.kind === "gate" ? numIn("sill", s.sill, "Sill (m, empty = the bed)") + numIn("opening", s.opening, "Opening (m)") + numIn("width", s.width, "Width (m, empty = the line)") : ""}
      ${s.kind === "pump" ? numIn("on", s.on, "Switches on at (m)") + numIn("off", s.off, "Switches off at (m)") + numIn("q", s.q, "Flow (m3/s)") + numIn("radius", s.radius, "Radius (m)") : ""}
    </div>
    ${s.kind === "gate" ? `<details><summary class="small">Or an opening series (hour, m per line)</summary><textarea data-f="opening_series" rows="3">${esc(s.opening_series ? seriesText(s.opening_series) : "")}</textarea></details>` : ""}
    ${s.kind === "pump" ? `<details><summary class="small">Or a lift curve (lift m, m3/s per line)</summary><textarea data-f="curve" rows="3">${esc(s.curve ? seriesText(s.curve) : "")}</textarea></details>` : ""}
    </div>`).join("");
}
function lineLen(p) { let s = 0; for (let i = 1; i < p.length; i++) s += Math.hypot(p[i][0] - p[i - 1][0], p[i][1] - p[i - 1][1]); return s; }
function structChanged(kind, list) { S.cur.cfg[kind] = list; change({ [kind]: list }, true); renderStructures(); markSteps(); draw(); }
for (const id of ["culvertList", "bridgeList", "breaklineList", "structureList"]) {
  $(id).onclick = (ev) => {
    const card = ev.target.closest(".card"); const act = ev.target.dataset.act; if (!card || !act) return;
    const kind = card.dataset.kind, i = +card.dataset.i;
    if (act === "del") { const l = S.cur.cfg[kind].slice(); l.splice(i, 1); structChanged(kind, l); }
    if (act === "move") startLine(kind, i);
  };
  $(id).onchange = (ev) => {
    const card = ev.target.closest(".card"); const f = ev.target.dataset.f; if (!card || !f) return;
    const kind = card.dataset.kind, i = +card.dataset.i; const l = S.cur.cfg[kind].slice();
    let v = ev.target.value;
    if (f === "opening_series" || f === "curve") {
      try { v = v.trim() ? parseSeries(v) : null; }
      catch (e) { fail(e); return; }
    } else if (ev.target.type === "number") v = v === "" ? null : +v;
    else if (f === "culvert") v = v.trim() || null;
    if (f === "blocked_pct") l[i] = { ...l[i], blocked: v ? v / 100 : 0 };
    else l[i] = { ...l[i], [f]: v };
    if (f === "shape" && v === "pipe") l[i].span = l[i].rise;
    structChanged(kind, l);
  };
}
function startLine(kind, i, structKind) {
  const resolved = kind === "structures" ? (structKind || S.cur.cfg.structures[i].kind) : null;
  const poly = kind === "breaklines" || (resolved && resolved !== "pump");
  S.line = { kind, i, pts: [], poly, structKind: resolved };
  setTool("line", kind === "culverts" ? "Click the culvert's upstream end, then its downstream end" :
    kind === "bridges" ? "Click one end of the bridge's upstream deck edge, then the other" :
    resolved === "pump" ? "Click the pump's intake, then its outlet" :
    resolved ? "Click along the line; double-click or press Enter to finish" :
    "Click along the top of the fill; double-click or press Enter to finish");
}
function finishPoly() {
  const L = S.line; if (!L || !L.poly) return;
  if (L.pts.length < 2) { toast("The line needs two points or more"); return; }
  if (L.kind === "breaklines") {
    const l = (S.cur.cfg.breaklines || []).slice();
    if (L.i < 0) l.push({ name: "breakline" + (l.length + 1), pts: L.pts, crest_z: null });
    else l[L.i] = { ...l[L.i], pts: L.pts };
    S.line = null; setTool(null); structChanged("breaklines", l);
    return;
  }
  const l = (S.cur.cfg.structures || []).slice();
  if (L.i < 0) l.push(newStructure(L.structKind, L.pts, l.length));
  else l[L.i] = { ...l[L.i], pts: L.pts };
  S.line = null; setTool(null); structChanged("structures", l);
}
$("addBreakline").onclick = () => startLine("breaklines", -1);
$("addWeir").onclick = () => startLine("structures", -1, "weir");
$("addRoad").onclick = () => startLine("structures", -1, "road");
$("addGate").onclick = () => startLine("structures", -1, "gate");
$("addPump").onclick = () => startLine("structures", -1, "pump");
document.addEventListener("keydown", (e) => { if (e.key === "Enter" && S.line && S.line.poly) finishPoly(); });
$("addCulvert").onclick = () => startLine("culverts", -1);
$("addBridge").onclick = () => startLine("bridges", -1);
function lineClick(w) {
  const L = S.line;
  if (L.poly) {   // a double-click's second click lands on the same spot
    const last = L.pts[L.pts.length - 1];
    if (!last || Math.hypot(w[0] - last[0], w[1] - last[1]) * S.view.s > 3) L.pts.push(w);
    draw(); return;
  }
  L.pts.push(w); draw();
  if (L.pts.length < 2) return;
  const [a, b] = L.pts;
  if (L.kind === "structures") {
    const l = (S.cur.cfg.structures || []).slice();
    const pts = [[a[0], a[1]], [b[0], b[1]]];
    if (L.i < 0) l.push(newStructure("pump", pts, l.length));
    else l[L.i] = { ...l[L.i], pts };
    S.line = null; setTool(null); structChanged("structures", l);
    return;
  }
  const l = S.cur.cfg[L.kind].slice();
  const geo = { x1: a[0], y1: a[1], x2: b[0], y2: b[1] };
  if (L.i < 0) l.push(L.kind === "culverts" ? { name: "culvert" + (l.length + 1), shape: "pipe", span: 1.2, rise: 1.2, barrels: 1, inv_up: null, inv_dn: null, n: null, inlet: "", blocked: 0, block_method: "area", ...geo }
                                            : { name: "bridge" + (l.length + 1), deck_top: null, low_chord: null, piers: 0, pier_width: null, ...geo });
  else l[L.i] = { ...l[L.i], ...geo };
  S.line = null; setTool(null); structChanged(L.kind, l);
}

// ------------------------------------------------------------------ water
function seriesText(s) { return s.map((r) => r.join(", ")).join("\n"); }
function parseSeries(txt) {
  const out = [];
  for (const line of txt.split(/\n/)) {
    const p = line.split(/[,\s;]+/).filter(Boolean);
    if (!p.length) continue;
    if (p.length < 2 || !isFinite(+p[0]) || !isFinite(+p[1])) throw new Error("each line needs: hour, value (" + line + ")");
    out.push([+p[0], +p[1]]);
  }
  return out;
}
function renderInflows() {
  const c = S.cur.cfg;
  $("inflows").innerHTML = c.inflows.map((q, i) => {
    const b = q.breach || {};
    const peak = Math.max(...q.series.map((r) => r[1]));
    return `<div class="card" data-i="${i}">
      <div class="head"><b>${esc(q.name)}</b><span><button class="small" data-act="move">Place on map</button> <button class="small" data-act="del">Remove</button></span></div>
      <div class="small muted">At ${fmt(q.x, 1)}, ${fmt(q.y, 1)} · peak ${fmt(peak, 1)} m3/s</div>
      ${q.kind === "breach" ? `<div class="grid2">
        <label>Peak flow (m3/s)<input data-b="peak" type="number" value="${b.peak ?? ""}"></label>
        <label>Time to peak (h)<input data-b="tp" type="number" step="any" value="${b.tp ?? ""}"></label>
        <label>Duration (h)<input data-b="duration" type="number" step="any" value="${b.duration ?? ""}"></label>
        <label>Base flow (m3/s)<input data-b="base" type="number" step="any" value="${b.base ?? 0}"></label></div>` : ""}
      <details ${q.kind === "breach" ? "" : "open"}><summary class="small">Hydrograph (hour, m3/s per line)</summary>
        <textarea data-act="series" rows="6">${esc(seriesText(q.series))}</textarea></details>
      <div class="chart" data-chart="${i}"></div></div>`;
  }).join("");
  c.inflows.forEach((q, i) => lineChart(document.querySelector(`[data-chart="${i}"]`), [{ x: q.series.map((r) => r[0]), y: q.series.map((r) => r[1]), label: "m3/s" }], "hour", "m3/s", 110));
}
$("inflows").onclick = (ev) => {
  const card = ev.target.closest(".card"); const act = ev.target.dataset.act; if (!card || !act) return;
  const i = +card.dataset.i;
  if (act === "del") { const inf = S.cur.cfg.inflows.slice(); inf.splice(i, 1); S.cur.cfg.inflows = inf; change({ inflows: inf }, true); renderInflows(); }
  if (act === "move") setTool("inflow:" + i, "Click where the water enters");
};
$("inflows").onchange = async (ev) => {
  const card = ev.target.closest(".card"); if (!card) return;
  const i = +card.dataset.i; const inf = S.cur.cfg.inflows.slice(); const q = { ...inf[i] };
  try {
    if (ev.target.dataset.act === "series") { q.series = parseSeries(ev.target.value); q.kind = "hydrograph"; q.breach = null; }
    else if (ev.target.dataset.b) {
      const b = { ...(q.breach || {}) };
      card.querySelectorAll("[data-b]").forEach((x) => (b[x.dataset.b] = x.value === "" ? null : +x.value));
      q.breach = b;
      if (b.peak && b.tp && b.duration) q.series = (await api("POST", "breach", b)).series;
    }
    inf[i] = q; S.cur.cfg.inflows = inf; change({ inflows: inf }, true); renderInflows();
  } catch (e) { fail(e); }
};
function centreOfArea() {
  const c = S.cur.cfg; const b = c.area || (S.cur.dem && S.cur.dem.bounds);
  return b ? [(b[0] + b[2]) / 2, (b[1] + b[3]) / 2] : [0, 0];
}
$("addBreach").onclick = async () => {
  const b = { peak: 500, tp: 0.5, duration: 6, base: 0 };
  const series = (await api("POST", "breach", b)).series;
  const [x, y] = centreOfArea();
  const inf = S.cur.cfg.inflows.concat([{ name: "breach" + (S.cur.cfg.inflows.length + 1), x, y, series, kind: "breach", breach: b }]);
  S.cur.cfg.inflows = inf; change({ inflows: inf }, true); renderInflows();
  setTool("inflow:" + (inf.length - 1), "Click where the breach water enters (just below the dam)");
};
$("addHydro").onclick = () => {
  const [x, y] = centreOfArea();
  const inf = S.cur.cfg.inflows.concat([{ name: "inflow" + (S.cur.cfg.inflows.length + 1), x, y, kind: "hydrograph",
    series: [[0, 0], [1, 100], [3, 100], [6, 0]] }]);
  S.cur.cfg.inflows = inf; change({ inflows: inf }, true); renderInflows();
  setTool("inflow:" + (inf.length - 1), "Click where the water enters");
};
function rainFromForm() {
  if (!$("rainOn").checked) return null;
  const d = +$("rainDepth").value, h = +$("rainHours").value;
  if (d > 0 && h > 0) return [[0, d / h], [h, d / h], [h + 0.001, 0]];
  return parseSeries($("rainSeries").value || "0, 0");
}
$("rainOn").onchange = () => { $("rainBox").hidden = !$("rainOn").checked; if (!$("rainOn").checked) change({ rain: null }, true); };
["rainDepth", "rainHours"].forEach((id) => ($(id).onchange = () => { try { const r = rainFromForm(); if (r) { $("rainSeries").value = seriesText(r); change({ rain: r }, true); } } catch (e) { fail(e); } }));
$("rainSeries").onchange = () => { try { $("rainDepth").value = ""; change({ rain: parseSeries($("rainSeries").value) }, true); } catch (e) { fail(e); } };

// ------------------------------------------------------------------ losses
const TEXTURES = ["sand", "loamy sand", "sandy loam", "loam", "silt loam", "sandy clay loam",
  "clay loam", "silty clay loam", "sandy clay", "silty clay", "clay"];
$("lossTexture").innerHTML = TEXTURES.map((t) => `<option value="${t}">${t}</option>`).join("");
function fillLosses() {
  const q = S.cur.cfg.losses;
  const level = (S.info && S.info.losses) || 0;
  $("lossOn").disabled = level === 0;
  $("lossOn").checked = !!q; $("lossBox").hidden = !q;
  $("lossNote").textContent = level === 0 ? "This copy of Boann has no losses (Boann 11.2.0 or newer)." :
    (q ? "" : "Off: all rain runs off. Losses run on acc, fv, fv2, dg2 and nit, and on the quadtree for acc and fv except ponded water soaking in. Not on subfv.");
  if (!q) return;
  $("lossMethod").value = q.method; $("lossCn").value = q.cn ?? 75; $("lossCnLc").checked = !!q.cn_landcover;
  $("lossHsg").value = q.hsg || "C"; $("lossTexture").value = q.texture || "loam";
  $("lossSat").value = q.saturation ?? 0.3; $("lossRunon").checked = !!q.runon;
  $("lossRecover").value = q.recovery_hours ?? ""; $("lossFrozen").value = q.frozen || "";
  $("lossFrozenCap").value = q.frozen_cap ?? ""; $("lossFrozenUntil").value = q.frozen_until ?? "";
  $("lossMelt").value = q.melt ? seriesText(q.melt) : ""; $("lossSwe").value = q.swe ?? "";
  $("lossReturn").value = q.return_frac ?? ""; $("lossReturnHours").value = q.return_hours ?? "";
  $("lossScs").hidden = q.method !== "scs"; $("lossGa").hidden = q.method !== "greenampt";
  $("lossCn").disabled = !!q.cn_landcover;
  // 13.3.0 parts need the newer engine
  for (const id of ["lossRunon", "lossRecover", "lossFrozen", "lossFrozenCap", "lossFrozenUntil", "lossMelt", "lossSwe",
                    "lossReturn", "lossReturnHours"])
    $(id).disabled = level < 2;
}
function lossesFromForm() {
  if (!$("lossOn").checked) return null;
  const num = (id) => ($(id).value === "" ? null : +$(id).value);
  const melt = $("lossMelt").value.trim();
  return { method: $("lossMethod").value, cn: num("lossCn"), cn_landcover: $("lossCnLc").checked,
           hsg: $("lossHsg").value, texture: $("lossTexture").value, saturation: num("lossSat"),
           runon: $("lossRunon").checked, recovery_hours: num("lossRecover"), frozen: $("lossFrozen").value,
           frozen_cap: num("lossFrozenCap"), frozen_until: num("lossFrozenUntil"),
           melt: melt ? parseSeries(melt) : null, swe: num("lossSwe"),
           return_frac: num("lossReturn"), return_hours: num("lossReturnHours") };
}
["lossOn", "lossMethod", "lossCn", "lossCnLc", "lossHsg", "lossTexture", "lossSat", "lossRunon", "lossRecover",
 "lossFrozen", "lossFrozenCap", "lossFrozenUntil", "lossMelt", "lossSwe", "lossReturn", "lossReturnHours"].forEach((id) => ($(id).onchange = () => {
  try {
    if (id === "lossOn" && $("lossOn").checked && !S.cur.cfg.losses)
      S.cur.cfg.losses = { method: "scs", cn: 75, hsg: "C", texture: "loam", saturation: 0.3 };
    const q = id === "lossOn" && $("lossOn").checked ? S.cur.cfg.losses : lossesFromForm();
    S.cur.cfg.losses = q; change({ losses: q }, true); fillLosses(); markSteps();
  } catch (e) { fail(e); }
}));

// ------------------------------------------------------------------ gauges
function renderGauges() {
  $("gaugeList").innerHTML = S.cur.cfg.gauges.map((g, i) =>
    `<div class="card" data-i="${i}"><div class="head"><input value="${esc(g.name)}" data-act="name"><button class="small" data-act="del">Remove</button></div>
     <div class="small muted">At ${fmt(g.x, 1)}, ${fmt(g.y, 1)}</div></div>`).join("");
}
$("placeGauge").onclick = () => setTool("gauge", "Click to place a gauge");
$("gaugeList").onclick = (ev) => {
  const card = ev.target.closest(".card"); if (!card || ev.target.dataset.act !== "del") return;
  const g = S.cur.cfg.gauges.slice(); g.splice(+card.dataset.i, 1); S.cur.cfg.gauges = g; change({ gauges: g }, true); renderGauges();
};
$("gaugeList").onchange = (ev) => {
  const card = ev.target.closest(".card"); if (!card || ev.target.dataset.act !== "name") return;
  const g = S.cur.cfg.gauges.slice(); g[+card.dataset.i] = { ...g[+card.dataset.i], name: ev.target.value };
  S.cur.cfg.gauges = g; change({ gauges: g }, true);
};

// ------------------------------------------------------------------ check and run
async function runChecks() {
  await flush();
  $("findings").innerHTML = '<li class="ok">Checking...</li>';
  try {
    const r = await api("GET", "study/" + S.cur.id + "/checks");
    S.findings = r;
    $("findings").innerHTML = r.findings.map((f) => `<li class="${f.level}">${esc(f.text)}</li>`).join("");
    const stop = r.findings.some((f) => f.level === "stop");
    $("runBtn").disabled = stop || S.cur.running;
    $("runBtn").title = stop ? "Fix the items marked in red first" : "";
    $("caseLink").href = "/api/study/" + S.cur.id + "/case.toml";
  } catch (e) { $("findings").innerHTML = `<li class="stop">${esc(e.message)}</li>`; }
}
$("recheck").onclick = runChecks;
$("runBtn").onclick = async () => {
  try { await api("POST", "study/" + S.cur.id + "/run"); S.cur.running = true; $("runBtn").disabled = true; startPoll(); }
  catch (e) { fail(e); }
};
$("cancelBtn").onclick = async () => { if (confirm("Cancel the run?")) await api("POST", "study/" + S.cur.id + "/cancel"); };
function stopPoll() { clearInterval(S.poll); S.poll = null; }
function startPoll() {
  stopPoll(); $("progress").hidden = false; $("cancelBtn").hidden = false;
  const id = S.cur.id;
  const tick = async () => {
    if (!S.cur || S.cur.id !== id) return stopPoll();
    let st; try { st = await api("GET", "study/" + id + "/run"); } catch (e) { return; }
    // Boann prints "member k/N" before member k runs, so k/N is 100% while the last member
    // is still going. Count a member finished only once the next one has been announced.
    const started = st.members_done || 0;
    const finished = st.members_total
      ? (st.state === "done" || st.state === "failed" || st.state === "cancelled" ? started : Math.max(0, started - 1))
      : 0;
    const frac = st.members_total ? Math.min(1, finished / st.members_total)
      : st.sim_h ? Math.min(1, st.t_h / st.sim_h) : 0;
    $("barFill").style.width = (100 * frac).toFixed(1) + "%";
    const el = st.elapsed_s || 0;
    const left = frac > 0.02 ? el * (1 - frac) / frac : null;
    $("progText").textContent = ({ running: "Running", starting: "Starting", cancelling: "Cancelling", done: "Done", failed: "Failed", cancelled: "Cancelled" }[st.state] || st.state) +
      (st.members_total ? ` · member ${started} of ${st.members_total}` : st.sim_h ? ` · ${fmt(st.t_h, 2)} of ${fmt(st.sim_h, 1)} h simulated` : "") +
      ` · ${fmtDur(el)} so far` + (left != null && st.state === "running" ? ` · about ${fmtDur(left)} left` : "") +
      (st.error ? " · " + st.error : "");
    $("log").textContent = (st.log || []).join("\n");
    if (st.mass) lineChart($("liveChart"), [{ x: st.mass.time_h, y: st.mass.area_m2.map((a) => a / 1e6), label: "wet area km2" }], "hour", "wet km2", 150);
    if (!["running", "starting", "cancelling"].includes(st.state)) {
      stopPoll(); $("cancelBtn").hidden = true; S.cur.running = false; $("runBtn").disabled = false;
      await loadStudies(); markSteps();
      if (st.state === "done") showStep("results");
    }
  };
  tick(); S.poll = setInterval(tick, 1500);
}
function fmtDur(s) { s = Math.round(s); if (s < 60) return s + " s"; if (s < 3600) return Math.round(s / 60) + " min"; return (s / 3600).toFixed(1) + " h"; }

// ------------------------------------------------------------------ results
const RAMPS = { depth: ["#c6e9fa", "#6baed6", "#3182bd", "#08306b"], speed: ["#fff5b4", "#feb24c", "#f03b20", "#800026"],
                arrival: ["#a50026", "#f46d43", "#fee090", "#e0f3f8"] };
async function loadResults() {
  let r;
  try { r = await api("GET", "study/" + S.cur.id + "/results"); } catch (e) { return fail(e); }
  S.results = r;
  const has = r.layers.length > 0;
  $("noResults").hidden = has; $("resBox").hidden = !has;
  if (!has) { S.layerImg = null; draw(); return; }
  $("layerBtns").innerHTML = r.layers.map((l) => `<button data-k="${l.key}">${esc(l.title)}</button>`).join("") + '<button data-k="">None</button>';
  if (!r.layers.find((l) => l.key === S.layer)) S.layer = r.layers[0].key;
  await showLayer(S.layer);
  const m = r.mass;
  $("massBox").innerHTML = m ? `In: ${fmt(m.inflow_total_m3 + m.rain_total_m3, 0)} m3 · out at the edges: ${fmt(m.outflow_total_m3, 0)} m3 · volume error ${fmt(m.error_pct, 4)} %` +
    (m.error_pct != null && (!isFinite(m.error_pct) || Math.abs(m.error_pct) > 1) ? ' <b style="color:var(--stop)">(over 1%: check the run)</b>' : "") : "";
  if (m) lineChart($("massChart"), [{ x: m.time_h, y: m.area_km2, label: "wet area km2" }], "hour", "wet km2", 140);
  $("gaugeCharts").innerHTML = "";
  if (r.gauges) for (const [name, s] of Object.entries(r.gauges.series)) {
    const div = document.createElement("div");
    div.innerHTML = `<h4>Gauge ${esc(name)}</h4><div class="chart"></div>`;
    $("gaugeCharts").appendChild(div);
    const f = S.units === "ft" ? 1 / FT : 1, du = S.units === "ft" ? "ft" : "m";
    lineChart(div.querySelector(".chart"), [{ x: r.gauges.time_h, y: (s.depth || []).map((v) => v == null ? v : v * f), label: "depth " + du },
      { x: r.gauges.time_h, y: (s.speed || []).map((v) => v == null ? v : v * f), label: "speed " + du + "/s", color: "#f03b20" }], "hour", "", 150);
  }
  const rec = r.record || {};
  $("recordBox").innerHTML = Object.entries(rec).filter(([k]) => k !== "outputs").map(([k, v]) =>
    `<div><b>${esc(k)}</b>: ${esc(typeof v === "object" ? JSON.stringify(v) : v)}</div>`).join("");
  $("reportLink").href = "/api/study/" + S.cur.id + "/report.pdf?" + Date.now();
  $("resFolder").textContent = r.folder + "/model/results";
  $("files").innerHTML = r.files.map((f, i) => (i && f.kind !== r.files[i - 1].kind ? '<li class="muted small">The engine\'s own grids and logs (ASCII):</li>' : "") +
    `<li><a href="/api/study/${S.cur.id}/file/${encodeURIComponent(f.name)}">${esc(f.name)}</a><span class="muted">${fmt(f.bytes / 1e6, 2)} MB</span></li>`).join("");
}
$("unitSel").value = S.units;
$("unitSel").onchange = () => { S.units = $("unitSel").value; localStorage.setItem("boann.units", S.units); if (S.step === "results") loadResults(); };
$("layerBtns").onclick = (ev) => { const b = ev.target.closest("button"); if (b) showLayer(b.dataset.k); };
async function showLayer(key) {
  S.layer = key;
  document.querySelectorAll("#layerBtns button").forEach((b) => b.classList.toggle("on", b.dataset.k === key));
  const l = S.results && S.results.layers.find((x) => x.key === key);
  if (!l) { S.layerImg = null; S.layerKey = null; $("legend").innerHTML = ""; draw(); return; }
  const img = new Image();
  img.src = `/api/study/${S.cur.id}/layer/${key}.png?` + Date.now();
  await img.decode().catch(() => {});
  S.layerImg = img; S.layerKey = l;
  if (l.classes) {
    $("legend").innerHTML = `<b>${esc(l.title)}</b><div class="classes">` + l.classes.map((c) =>
      `<div><span class="sw" style="background:${c.colour}"></span><b>${c.class}</b> ${esc(c.meaning)}</div>`).join("") +
      `</div><div class="small muted">From peak depth, speed and depth x speed. Not a dam hazard classification. ${key === "ens_hmax" ? "The highest class any ensemble run reached at each cell; saved as ensemble/ensemble_hazard_max.tif." : "Also saved as run_hazard_class.tif."}</div>`;
  } else {
    const [pk, u] = conv(l.peak, l.units), [lo] = conv(l.min, l.units), [hi] = conv(l.max, l.units);
    $("legend").innerHTML = `<b>${esc(l.title)}</b> (${esc(u)}) · highest ${fmt(pk, 2)}
    <div class="ramp" style="background:linear-gradient(90deg,${RAMPS[l.ramp].join(",")})"></div>
    <div class="ends"><span>${fmt(lo, 2)}</span><span>${fmt(hi, 2)}${key === "arrival" ? " h" : "+"}</span></div>`;
  }
  draw();
}

// ------------------------------------------------------------------ charts (SVG)
function lineChart(el, series, xlab, ylab, h) {
  if (!el) return;
  const W = 360, H = h || 150, L = 44, B = 22, T = 8, R = 8;
  const xs = series.flatMap((s) => s.x), ys = series.flatMap((s) => s.y).filter((v) => v != null && isFinite(v));
  if (!xs.length || !ys.length) { el.innerHTML = ""; return; }
  const x0 = Math.min(...xs), x1 = Math.max(...xs) || 1, y0 = 0, y1 = Math.max(...ys) * 1.05 || 1;
  const sx = (x) => L + (x - x0) / ((x1 - x0) || 1) * (W - L - R), sy = (y) => H - B - (y - y0) / (y1 - y0) * (H - B - T);
  const cols = ["#1f5f99", "#f03b20", "#2e7d32"];
  let svg = `<svg viewBox="0 0 ${W} ${H}" preserveAspectRatio="none">`;
  for (let k = 0; k <= 4; k++) { const y = y0 + (y1 - y0) * k / 4;
    svg += `<line x1="${L}" x2="${W - R}" y1="${sy(y)}" y2="${sy(y)}" stroke="#e3e8ee"/><text x="${L - 4}" y="${sy(y) + 3}" font-size="9" text-anchor="end" fill="#66717e">${fmt(y, y1 < 10 ? 2 : 0)}</text>`; }
  for (let k = 0; k <= 4; k++) { const x = x0 + (x1 - x0) * k / 4;
    svg += `<text x="${sx(x)}" y="${H - 8}" font-size="9" text-anchor="middle" fill="#66717e">${fmt(x, 1)}</text>`; }
  svg += `<text x="${W - R}" y="${H - 1}" font-size="9" text-anchor="end" fill="#66717e">${esc(xlab)}</text>`;
  series.forEach((s, i) => {
    let d = ""; let pen = false;
    s.x.forEach((x, j) => { const y = s.y[j]; if (y == null || !isFinite(y)) { pen = false; return; }
      d += (pen ? "L" : "M") + sx(x).toFixed(1) + "," + sy(y).toFixed(1); pen = true; });
    svg += `<path d="${d}" fill="none" stroke="${s.color || cols[i % 3]}" stroke-width="1.6"/>`;
    svg += `<text x="${L + 6 + i * 90}" y="${T + 9}" font-size="9.5" fill="${s.color || cols[i % 3]}">${esc(s.label)}</text>`;
  });
  el.innerHTML = svg + "</svg>";
}

// ------------------------------------------------------------------ map
const cv = $("map"), cx = cv.getContext("2d");
function bounds() { return S.cur && S.cur.dem && !S.cur.dem.error ? S.cur.dem.bounds : null; }
function resize() { const r = cv.getBoundingClientRect(); const dpr = window.devicePixelRatio || 1;
  cv.width = Math.max(1, r.width * dpr); cv.height = Math.max(1, r.height * dpr); cx.setTransform(dpr, 0, 0, dpr, 0, 0); draw(); }
window.addEventListener("resize", resize);
function fit() { const b = bounds(); if (!b) return; const r = cv.getBoundingClientRect();
  const s = Math.min(r.width / (b[2] - b[0]), r.height / (b[3] - b[1])) * 0.95;
  S.view = { s, x: (b[0] + b[2]) / 2, y: (b[1] + b[3]) / 2 }; S.base.key = ""; resize(); }
function w2s(x, y) { const r = cv.getBoundingClientRect(); return [(x - S.view.x) * S.view.s + r.width / 2, r.height / 2 - (y - S.view.y) * S.view.s]; }
function s2w(px, py) { const r = cv.getBoundingClientRect(); return [S.view.x + (px - r.width / 2) / S.view.s, S.view.y - (py - r.height / 2) / S.view.s]; }
function drawImg(img, b) { if (!img || !img.complete || !img.naturalWidth) return;
  const [x0, y0] = w2s(b[0], b[3]), [x1, y1] = w2s(b[2], b[1]); cx.imageSmoothingEnabled = false; cx.drawImage(img, x0, y0, x1 - x0, y1 - y0); }
function draw() {
  const r = cv.getBoundingClientRect(); cx.clearRect(0, 0, r.width, r.height);
  const b = bounds();
  if (!b || !S.view) { cx.fillStyle = "#66717e"; cx.font = "14px system-ui"; cx.fillText(S.cur ? "Pick a DEM to see the map" : "", 20, 30); return; }
  const baseOn = drawBasemap();
  cx.save(); cx.globalAlpha = baseOn ? 0.35 : 1; drawImg(S.terrainImg, b); cx.restore();
  if (S.wsImg && c0().watershed && S.step !== "results") drawImg(S.wsImg, c0().watershed.bounds);
  if (S.layerImg && S.step === "results" && S.layerKey) drawImg(S.layerImg, S.layerKey.bounds);
  if (S.meshImg && c0().mesh_preview && $("meshShow").checked && ["area", "structures"].includes(S.step)) drawImg(S.meshImg, c0().mesh_preview.bounds);
  const c = S.cur.cfg;
  if (c.area) { const [x0, y0] = w2s(c.area[0], c.area[3]), [x1, y1] = w2s(c.area[2], c.area[1]);
    cx.save(); cx.fillStyle = "rgba(20,30,45,.35)"; cx.beginPath(); cx.rect(0, 0, r.width, r.height); cx.rect(x0, y0, x1 - x0, y1 - y0); cx.fill("evenodd");
    cx.strokeStyle = "#ffd54f"; cx.lineWidth = 2; cx.strokeRect(x0, y0, x1 - x0, y1 - y0); cx.restore(); }
  if (S.drag && S.drag.area) { const [a, bb] = [S.drag.a, S.drag.b]; cx.strokeStyle = "#ffd54f"; cx.setLineDash([6, 4]); cx.lineWidth = 2;
    cx.strokeRect(Math.min(a[0], bb[0]), Math.min(a[1], bb[1]), Math.abs(bb[0] - a[0]), Math.abs(bb[1] - a[1])); cx.setLineDash([]); }
  c.inflows.forEach((q) => marker(q.x, q.y, "#d32f2f", q.name, "tri"));
  c.gauges.forEach((g) => marker(g.x, g.y, "#1f5f99", g.name, "dot"));
  c.culverts.forEach((q) => structLine(q, "#00897b", q.name, true));
  c.bridges.forEach((b) => structLine(b, "#6d4c41", b.name, false));
  (c.breaklines || []).forEach((b) => polyLine(b.pts, "#ef6c00", b.name));
  (c.structures || []).forEach((s) => polyLine(s.pts, STRUCT_COL[s.kind] || "#455a64", s.name));
  if (S.line && S.line.poly && S.line.pts.length) polyLine(S.line.pts, S.line.kind === "breaklines" ? "#ef6c00" : (STRUCT_COL[S.line.structKind] || "#455a64"), "");
  else if (S.line && S.line.pts.length === 1) marker(S.line.pts[0][0], S.line.pts[0][1], S.line.structKind ? (STRUCT_COL[S.line.structKind] || "#00897b") : "#00897b", "", "dot");
  if (c.watershed && S.step === "area") marker(c.watershed.outlet[0], c.watershed.outlet[1], "#6200ea", "outlet", "dot");
  if (S.probe) marker(S.probe[0], S.probe[1], "#000", "", "cross");
  // scale bar
  const um = unitM(); const m = niceLen(120 / S.view.s * um); const px = m / um * S.view.s;
  cx.fillStyle = "rgba(255,255,255,.85)"; cx.fillRect(r.width - px - 30, r.height - 30, px + 20, 22);
  cx.fillStyle = "#1d2733"; cx.fillRect(r.width - px - 20, r.height - 14, px, 3); cx.font = "11px system-ui";
  cx.fillText(m >= 1000 ? m / 1000 + " km" : m + " m", r.width - px - 20, r.height - 18);
}
function c0() { return S.cur.cfg; }
function structLine(q, col, label, arrow) {
  const [x1, y1] = w2s(q.x1, q.y1), [x2, y2] = w2s(q.x2, q.y2);
  cx.save(); cx.strokeStyle = "#fff"; cx.lineWidth = 6; cx.beginPath(); cx.moveTo(x1, y1); cx.lineTo(x2, y2); cx.stroke();
  cx.strokeStyle = col; cx.lineWidth = 3.5; cx.beginPath(); cx.moveTo(x1, y1); cx.lineTo(x2, y2); cx.stroke();
  if (arrow) { const a = Math.atan2(y2 - y1, x2 - x1); cx.fillStyle = col; cx.beginPath(); cx.moveTo(x2, y2);
    cx.lineTo(x2 - 10 * Math.cos(a - 0.45), y2 - 10 * Math.sin(a - 0.45)); cx.lineTo(x2 - 10 * Math.cos(a + 0.45), y2 - 10 * Math.sin(a + 0.45)); cx.fill(); }
  cx.font = "12px system-ui"; cx.lineWidth = 3; cx.strokeStyle = "#fff"; cx.strokeText(label, (x1 + x2) / 2 + 8, (y1 + y2) / 2 - 6);
  cx.fillStyle = "#1d2733"; cx.fillText(label, (x1 + x2) / 2 + 8, (y1 + y2) / 2 - 6); cx.restore();
}
function polyLine(pts, col, label) {
  if (!pts.length) return;
  const sp = pts.map((p) => w2s(p[0], p[1]));
  cx.save(); cx.lineJoin = "round";
  for (const [w, c] of [[6, "#fff"], [3, col]]) { cx.strokeStyle = c; cx.lineWidth = w; cx.beginPath(); sp.forEach(([x, y], i) => (i ? cx.lineTo(x, y) : cx.moveTo(x, y))); cx.stroke(); }
  sp.forEach(([x, y]) => { cx.fillStyle = col; cx.beginPath(); cx.arc(x, y, 2.5, 0, 7); cx.fill(); });
  if (label) { const [x, y] = sp[Math.floor(sp.length / 2)]; cx.font = "12px system-ui"; cx.lineWidth = 3; cx.strokeStyle = "#fff"; cx.strokeText(label, x + 8, y - 6); cx.fillStyle = "#1d2733"; cx.fillText(label, x + 8, y - 6); }
  cx.restore();
}
function niceLen(v) { const p = Math.pow(10, Math.floor(Math.log10(v))); for (const k of [1, 2, 5, 10]) if (k * p >= v) return k * p; return 10 * p; }
function marker(x, y, col, label, kind) {
  const [px, py] = w2s(x, y); cx.save(); cx.fillStyle = col; cx.strokeStyle = "#fff"; cx.lineWidth = 2; cx.beginPath();
  if (kind === "tri") { cx.moveTo(px, py - 9); cx.lineTo(px + 8, py + 6); cx.lineTo(px - 8, py + 6); cx.closePath(); }
  else if (kind === "cross") { cx.strokeStyle = col; cx.moveTo(px - 7, py); cx.lineTo(px + 7, py); cx.moveTo(px, py - 7); cx.lineTo(px, py + 7); cx.stroke(); cx.restore(); return; }
  else cx.arc(px, py, 6, 0, 7);
  cx.fill(); cx.stroke();
  if (label) { cx.font = "12px system-ui"; cx.lineWidth = 3; cx.strokeText(label, px + 10, py + 4); cx.fillStyle = "#1d2733"; cx.fillText(label, px + 10, py + 4); }
  cx.restore();
}
function setTool(t, hint) { S.tool = t; cv.classList.toggle("tool", !!t); $("mapHint").textContent = t ? hint + " (Esc to stop)" : ""; }
document.addEventListener("keydown", (e) => { if (e.key === "Escape") { setTool(null); S.drag = null; S.line = null; draw(); } });
function evPos(e) { const r = cv.getBoundingClientRect(); return [e.clientX - r.left, e.clientY - r.top]; }
cv.addEventListener("mousedown", (e) => {
  if (!S.view) return; const p = evPos(e);
  if (S.tool === "area") S.drag = { area: true, a: p, b: p };
  else S.drag = { pan: true, last: p, moved: false };
});
cv.addEventListener("mousemove", (e) => {
  if (!S.view) return; const p = evPos(e); const w = s2w(...p);
  $("coords").textContent = `${fmt(w[0], 1)}, ${fmt(w[1], 1)}`;
  if (!S.drag) return;
  if (S.drag.area) { S.drag.b = p; draw(); }
  else { const dx = p[0] - S.drag.last[0], dy = p[1] - S.drag.last[1];
    if (Math.abs(dx) + Math.abs(dy) > 2) S.drag.moved = true;
    S.view.x -= dx / S.view.s; S.view.y += dy / S.view.s; S.drag.last = p; draw(); }
});
cv.addEventListener("mouseup", async (e) => {
  if (!S.drag) return; const d = S.drag; S.drag = null; const p = evPos(e);
  if (d.area) {
    const a = s2w(...d.a), b = s2w(...p);
    if (Math.abs(d.a[0] - p[0]) < 8 || Math.abs(d.a[1] - p[1]) < 8) { draw(); return; }
    const box = [Math.min(a[0], b[0]), Math.min(a[1], b[1]), Math.max(a[0], b[0]), Math.max(a[1], b[1])];
    setTool(null); S.cur.cfg.area = box; change({ area: box }, true); return;
  }
  if (d.pan && d.moved) return;
  const w = s2w(...p);
  if (S.tool && S.tool.startsWith("inflow:")) {
    const i = +S.tool.split(":")[1]; const inf = S.cur.cfg.inflows.slice(); inf[i] = { ...inf[i], x: w[0], y: w[1] };
    S.cur.cfg.inflows = inf; setTool(null); change({ inflows: inf }, true); renderInflows(); draw(); return;
  }
  if (S.tool === "outlet") { setTool(null); findWatershed(w[0], w[1]); return; }
  if (S.tool === "line" && S.line) { lineClick(w); return; }
  if (S.tool === "blocks") {
    const b = c0().mesh_preview && c0().mesh_preview.bounds;
    if (!b || !S.meshImg || !S.meshImg.naturalWidth) { fail(new Error("Preview the grid first")); return; }
    const col = Math.floor((w[0] - b[0]) / ((b[2] - b[0]) / S.meshImg.naturalWidth));
    const row = Math.floor((b[3] - w[1]) / ((b[3] - b[1]) / S.meshImg.naturalHeight));
    try {
      S.cur = await api("POST", "study/" + S.cur.id + "/blocks", { row, col });
      await loadMesh(); renderMesh(); draw();
    } catch (err) { fail(err); }
    return;
  }
  if (S.tool === "gauge") {
    const g = S.cur.cfg.gauges.concat([{ name: "gauge" + (S.cur.cfg.gauges.length + 1), x: w[0], y: w[1] }]);
    S.cur.cfg.gauges = g; change({ gauges: g }, true); renderGauges(); draw(); return;
  }
  if (S.step === "results" && S.results && S.results.layers.length) {
    S.probe = w; draw();
    const v = await api("GET", `study/${S.cur.id}/value?x=${w[0]}&y=${w[1]}`);
    $("pointVals").innerHTML = `<b>At ${fmt(w[0], 1)}, ${fmt(w[1], 1)}</b>` + Object.values(v).map((o) =>
      { const [v2, u2] = typeof o.value === "number" ? conv(o.value, o.units) : [o.value, o.units];
        return `<div>${esc(o.title)}: ${v2 == null ? "dry" : (typeof v2 === "number" ? fmt(v2, 2) : esc(v2)) + " " + esc(u2)}</div>`; }).join("");
  }
});
cv.addEventListener("dblclick", (e) => { if (S.line && S.line.poly) { e.preventDefault(); finishPoly(); } });
cv.addEventListener("wheel", (e) => { if (!S.view) return; e.preventDefault(); zoomAt(evPos(e), e.deltaY < 0 ? 1.25 : 0.8); }, { passive: false });
function zoomAt(p, f) { const w = s2w(...p); S.view.s *= f; const w2 = s2w(...p); S.view.x += w[0] - w2[0]; S.view.y += w[1] - w2[1]; draw(); }
$("zoomIn").onclick = () => { if (S.view) { const r = cv.getBoundingClientRect(); zoomAt([r.width / 2, r.height / 2], 1.5); } };
$("zoomOut").onclick = () => { if (S.view) { const r = cv.getBoundingClientRect(); zoomAt([r.width / 2, r.height / 2], 1 / 1.5); } };
$("zoomFit").onclick = fit;

// ------------------------------------------------------------------ basemap
$("basemapSel").value = S.base.src;
$("basemapSel").onchange = () => { S.base.src = $("basemapSel").value; localStorage.setItem("boann.basemap", S.base.src);
  if (S.cur) change({ report_basemap: S.base.src || "none" }, true);   // the report's maps use the same
  S.base.key = ""; S.base.tiles = []; draw(); };
let baseTimer = null;
function wantTiles() {
  // the tiles for the view, asked for a moment after the view stops moving
  if (!S.base.src || !S.view || !bounds()) return;
  const r = cv.getBoundingClientRect();
  const [x0, y1] = s2w(0, 0), [x1, y0] = s2w(r.width, r.height);
  const b = bounds();
  const box = [Math.max(x0, b[0]), Math.max(y0, b[1]), Math.min(x1, b[2]), Math.min(y1, b[3])];
  if (box[2] <= box[0] || box[3] <= box[1]) return;
  const mpp = unitM() / S.view.s;
  const key = [S.cur.id, S.base.src, ...box.map((v) => Math.round(v)), mpp.toFixed(2)].join("/");
  if (key === S.base.key) return;
  clearTimeout(baseTimer);
  baseTimer = setTimeout(async () => {
    S.base.key = key;
    try {
      const q = `src=${S.base.src}&x0=${box[0]}&y0=${box[1]}&x1=${box[2]}&y1=${box[3]}&mpp=${mpp}`;
      const r = await api("GET", "study/" + S.cur.id + "/basemap?" + q);
      S.base.tiles = r.tiles; S.base.note = r.error || r.attribution || "";
      for (const t of r.tiles) {
        const id = `${S.base.src}/${t.z}/${t.x}/${t.y}`;
        if (!S.base.imgs.has(id)) {
          const img = new Image(); img.onload = () => draw(); img.onerror = () => {};
          img.src = "/api/tile/" + id; S.base.imgs.set(id, img);
          if (S.base.imgs.size > 600) S.base.imgs.delete(S.base.imgs.keys().next().value);
        }
      }
      draw();
    } catch (e) { S.base.note = "Basemap: " + e.message; }
  }, 250);
}
function drawBasemap() {
  $("attrib").textContent = S.base.src ? S.base.note : "";
  if (!S.base.src) return false;
  wantTiles();
  let any = false;
  const dpr = window.devicePixelRatio || 1;
  for (const t of S.base.tiles) {
    const img = S.base.imgs.get(`${S.base.src}/${t.z}/${t.x}/${t.y}`);
    if (!img || !img.complete || !img.naturalWidth) continue;
    const p0 = w2s(...t.p0), p1 = w2s(...t.p1), p2 = w2s(...t.p2);
    const n = img.naturalWidth, f = 1.004;      // a hair larger so tile seams do not show
    cx.save();
    cx.setTransform(dpr * (p1[0] - p0[0]) / n * f, dpr * (p1[1] - p0[1]) / n * f,
                    dpr * (p2[0] - p0[0]) / n * f, dpr * (p2[1] - p0[1]) / n * f, dpr * p0[0], dpr * p0[1]);
    cx.imageSmoothingEnabled = true;
    cx.drawImage(img, 0, 0);
    cx.restore();
    any = true;
  }
  return any;
}

resize();
start();
