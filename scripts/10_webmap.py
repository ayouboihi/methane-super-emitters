"""Interactive map for GitHub Pages: docs/index.html + docs/data/{sources,pairs}.geojson + docs/data/meta.json.
Layers: European/Mediterranean sources coloured by scene-noise stratum, and all coincident plumes (detected or not)."""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src import config as C  # noqa: E402

D = C.DOCS / "data"


def fc(rows):
    return {"type": "FeatureCollection", "features": [
        {"type": "Feature", "geometry": {"type": "Point", "coordinates": [round(r.pop("lon"), 4), round(r.pop("lat"), 4)]},
         "properties": r} for r in rows]}


def clean(v):
    if isinstance(v, (float, np.floating)):
        return None if not np.isfinite(v) else round(float(v), 3)
    if isinstance(v, (np.integer,)):
        return int(v)
    if isinstance(v, (np.bool_,)):
        return bool(v)
    return v


def main():
    D.mkdir(parents=True, exist_ok=True)
    ns = pd.read_csv(C.OUT / "noise_strata.csv").set_index("stratum")
    s = pd.read_csv(C.OUT / "europe_sources.csv")
    cols = ["lon", "lat", "country", "place", "sector", "n", "q_med", "q_max", "first", "last", "n_scenes", "sigma",
            "n_det", "stratum", "syn_q50", "monitorable_optimistic"]
    rows = [{k: clean(r[k]) for k in cols} for _, r in s.iterrows()]
    for r in rows:
        r["first"], r["last"] = str(r["first"])[:10], str(r["last"])[:10]
    (D / "sources.geojson").write_text(json.dumps(fc(rows), ensure_ascii=False), encoding="utf-8")

    m = pd.read_csv(C.WORK / "ds" / "meta.csv")
    m = m[m.kind == "pair"]
    ev = pd.read_csv(C.OUT / "eval_chips.csv")[["id", "det_strat", "stratum", "sigma"]]
    m = m.merge(ev, on="id", how="left")
    prow = []
    for _, r in m.iterrows():
        prow.append(dict(lon=r.lon, lat=r.lat, q=clean(r.q_kgh), sector=r.sector, country=clean(r.country),
                         t=str(r.t)[:10], split=r.split, det=clean(r.det_strat) if r.split in ("test", "europe", "val") else None,
                         stratum=clean(r.stratum), sigma=clean(r.sigma)))
    prow.sort(key=lambda r: (r["det"] is not None, bool(r["det"])))      # detected plumes drawn on top
    (D / "pairs.geojson").write_text(json.dumps(fc(prow), ensure_ascii=False), encoding="utf-8")

    ok = s[s.stratum.notna()]
    w = ok.q_med.fillna(0)
    meta = dict(
        n_pairs=int(len(m)), n_sources=int(len(s)), n_scored=int(len(ok)),
        q50={k: (round(float(ns.syn_q50[k]) / 1000, 1) if ns.syn_q50[k] < 1e6 else None) for k in ns.index},
        real_ge5={k: [int(ns.real_hits_ge5t[k]), int(ns.n_real_ge5t[k])] for k in ns.index},
        edges=json.loads((C.OUT / "strata.json").read_text())["edges"],
        strata={k: int(v) for k, v in ok.stratum.value_counts().items()},
        mon_opt=round(100 * float(ok.monitorable_optimistic.mean()), 1),
        mon_opt_em=round(100 * float(w[ok.monitorable_optimistic].sum() / w.sum()), 1),
        n_mon=int(ok.monitorable_optimistic.sum()),
        q_med_eu=round(float(s.q_med.median()) / 1000, 2),
    )
    (D / "meta.json").write_text(json.dumps(meta), encoding="utf-8")
    (C.DOCS / "index.html").write_text(HTML, encoding="utf-8")
    print(meta)


HTML = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Can Sentinel-2 see Europe's methane super-emitters? | tested on 4,700 coincident plumes</title>
<meta name="description" content="Sentinel-2 methane detection tested on Carbon Mapper plumes, with limits from synthetic plumes on real scenes, and what they mean for coal mines and landfills in Europe and the Mediterranean.">
<link rel="stylesheet" href="https://unpkg.com/leaflet@1.9.4/dist/leaflet.css">
<style>
  :root { --bg:#0f1115; --panel:#171a21; --line:#2a2f3a; --text:#e6e8ec; --mute:#9aa3b2; --acc:#338ced; }
  * { box-sizing:border-box; }
  html, body { margin:0; height:100%; background:var(--bg); color:var(--text);
    font:14px/1.45 system-ui, -apple-system, "Segoe UI", Roboto, sans-serif; }
  #map { position:absolute; inset:0 0 0 410px; background:#0f1115; }
  #panel { position:absolute; left:0; top:0; bottom:0; width:410px; overflow-y:auto; padding:20px 20px 28px;
    background:var(--panel); border-right:1px solid var(--line); }
  h1 { font-size:19px; margin:0 0 6px; line-height:1.25; }
  h2 { font-size:13px; text-transform:uppercase; letter-spacing:.6px; color:var(--mute); margin:20px 0 8px; font-weight:600; }
  .sub { color:var(--mute); margin:0 0 14px; font-size:13px; }
  .seg { display:grid; grid-template-columns:1fr 1fr; gap:6px; margin:10px 0 12px; }
  .seg button { padding:7px 6px; border-radius:8px; border:1px solid var(--line); background:transparent;
    color:var(--text); cursor:pointer; font:inherit; font-size:12.5px; }
  .seg button.on { background:var(--acc); border-color:var(--acc); color:#0b1220; font-weight:600; }
  .kpis { display:grid; grid-template-columns:1fr 1fr; gap:10px; margin:12px 0 4px; }
  .kpi { font-size:12px; color:var(--mute); }
  .kpi b { display:block; color:var(--text); font-size:20px; font-weight:650; }
  .kpi i { font-style:normal; font-size:12px; color:var(--mute); }
  .lg div { font-size:12.5px; margin:3px 0; }
  .dot { display:inline-block; width:11px; height:11px; border-radius:50%; margin-right:7px; vertical-align:-1px; border:1px solid #0f1115; }
  .note { font-size:12px; color:var(--mute); border-top:1px solid var(--line); margin-top:18px; padding-top:12px; }
  .note a { color:var(--acc); }
  #info { min-height:60px; font-size:12.5px; }
  #info b { color:var(--text); }
  table { border-collapse:collapse; width:100%; font-size:12.5px; }
  td { padding:2px 0; } td:last-child { text-align:right; color:var(--text); }
  .leaflet-tooltip { background:#1d212a; color:var(--text); border:1px solid var(--line); }
  @media (max-width: 800px) {
    #panel { position:relative; width:auto; height:auto; bottom:auto; border-right:0; border-bottom:1px solid var(--line); }
    #map { position:relative; inset:auto; height:70vh; }
  }
</style>
</head>
<body>
<div id="panel">
  <h1>Can Sentinel-2 see Europe's methane super-emitters?</h1>
  <p class="sub">How well a U-Net finds methane plumes in Sentinel-2 images: detection limits from synthetic plumes on real scenes, a check against Carbon Mapper plumes observed within 3&nbsp;h, and the result applied to every coal mine, landfill and oil &amp; gas source Carbon Mapper has seen in Europe and the Mediterranean.</p>
  <div class="kpis" id="kpis"></div>

  <h2>Layer</h2>
  <div class="seg" id="layers">
    <button data-l="src" class="on">European sources</button>
    <button data-l="pairs">All coincident plumes</button>
  </div>
  <div class="lg" id="lg"></div>

  <h2>Selected</h2>
  <div id="info" class="kpi">Hover over or tap a point.</div>

  <div class="note">
    <b>Scene noise σ</b>: robust spread of the Sentinel-2 multi-band multi-pass signal (B12/B11 change against earlier scenes) around the source. It measures how much the surface itself changes between scenes; methane has to produce a larger signal than this to be seen.
    <b>Detection limit</b>: emission rate detected half of the time at a 5&nbsp;% false-alarm rate, from synthetic plumes. There are too few large real plumes (28 of at least 5&nbsp;t/h) for a precise limit of their own.
    <b>Above the limit</b>: the largest plume Carbon Mapper has seen at the source exceeds the synthetic limit of its noise class. The limits hold for the U-Net and reference scenes used here; other methods may do better.<br><br>
    Data: Carbon Mapper (CC BY 4.0), Copernicus Sentinel-2 L2A via Microsoft Planetary Computer, HITRAN. &middot;
    <a href="https://github.com/ayouboihi/methane-super-emitters">Code &amp; paper</a> &middot; Ayoub Oihi
  </div>
</div>
<div id="map"></div>
<script src="https://unpkg.com/leaflet@1.9.4/dist/leaflet.js"></script>
<script>
const map = L.map("map", { zoomSnap: 0.25, maxZoom: 14 }).fitBounds([[34, -11], [60, 40]]);
L.tileLayer("https://server.arcgisonline.com/ArcGIS/rest/services/Canvas/World_Dark_Gray_Base/MapServer/tile/{z}/{y}/{x}",
  { maxZoom: 16, attribution: "Tiles &copy; Esri" }).addTo(map);
const sat = L.tileLayer("https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}",
  { maxZoom: 18, attribution: "Imagery &copy; Esri" });
map.on("zoomend", () => { if (map.getZoom() >= 12) sat.addTo(map); else map.removeLayer(sat); });
const $ = id => document.getElementById(id);
const COL = { low: "#257de0", mid: "#f47230", high: "#00b894" };
const NAME = { low: "low noise", mid: "medium noise", high: "high noise" };
const SECT = { oil_gas: "oil & gas", waste: "waste", coal: "coal", other: "other", wastewater: "wastewater", livestock: "livestock" };
const fmt = (v, d = 1) => v == null ? "–" : v.toFixed(d);
let M, layers = {};

function row(k, v) { return `<tr><td>${k}</td><td>${v}</td></tr>`; }
function srcInfo(p) {
  const lim = p.stratum ? (M.q50[p.stratum] == null ? "not reached" : `${M.q50[p.stratum]} t/h`) : "–";
  $("info").innerHTML = `<b>${p.place || "–"}, ${p.country}</b> · ${SECT[p.sector] || p.sector}<table>
    ${row("Carbon Mapper plumes", `${p.n} (${p.first} – ${p.last})`)}
    ${row("Median / largest plume", `${fmt(p.q_med / 1000, 2)} / ${fmt(p.q_max / 1000, 2)} t/h`)}
    ${row("Scene noise σ", p.sigma == null ? "–" : `${fmt(p.sigma, 1)} % (${NAME[p.stratum]})`)}
    ${row("Detection limit (50 %)", lim)}
    ${row("Above the limit of this method", p.stratum ? (p.monitorable_optimistic ? "yes (largest plumes)" : "no") : "–")}
    ${row("U-Net detections", p.n_scenes ? `${p.n_det} of ${p.n_scenes} clear scenes` : "–")}</table>`;
}
function pairInfo(p) {
  const d = p.det == null ? "training region" : (p.det ? "detected" : "not detected");
  $("info").innerHTML = `<b>${p.country || "–"}</b> · ${SECT[p.sector] || p.sector} · ${p.t}<table>
    ${row("Emission (Carbon Mapper)", p.q == null ? "–" : `${fmt(p.q / 1000, 2)} t/h`)}
    ${row("Scene noise σ", p.sigma == null ? "–" : `${fmt(p.sigma, 1)} % (${NAME[p.stratum]})`)}
    ${row("Sentinel-2 (U-Net)", d)}</table>`;
}
function legend(l) {
  if (l === "src") {
    $("lg").innerHTML = ["low", "mid", "high"].map(k => `<div><span class="dot" style="background:${COL[k]}"></span>${NAME[k]} &middot; ${M.strata[k] || 0} sources &middot; limit ${M.q50[k] == null ? "not reached" : M.q50[k] + " t/h"}</div>`).join("")
      + `<div style="color:var(--mute);margin-top:4px">Circle size: median plume. Zoom in for satellite imagery.</div>`;
  } else {
    $("lg").innerHTML = `<div><span class="dot" style="background:#f2a600"></span>flagged by the U-Net (about 5 % of plume-free scenes are flagged too)</div>
      <div><span class="dot" style="background:#6b7280"></span>not detected</div>
      <div><span class="dot" style="background:#3a3f4b"></span>training region (not evaluated)</div>`;
  }
}
function show(l) {
  Object.values(layers).forEach(x => map.removeLayer(x)); layers[l].addTo(map); legend(l);
  document.querySelectorAll("#layers button").forEach(b => b.classList.toggle("on", b.dataset.l === l));
}
Promise.all(["meta.json", "sources.geojson", "pairs.geojson"].map(f => fetch("data/" + f).then(r => r.json()))).then(([m, s, p]) => {
  M = m;
  $("kpis").innerHTML = `<div class="kpi">Detection limit, quietest scenes<b>${m.q50.low} t/h</b><i>synthetic plumes · real ≥ 5 t/h: ${m.real_ge5.low[0]} of ${m.real_ge5.low[1]} flagged</i></div>
    <div class="kpi">Sources above this method's limit<b>${m.n_mon} of ${m.n_scored}</b><i>largest plume · median source ${m.q_med_eu} t/h</i></div>`;
  layers.src = L.geoJSON(s, { pointToLayer: (f, ll) => L.circleMarker(ll, {
      radius: Math.max(4, Math.min(16, Math.sqrt((f.properties.q_med || 300) / 60))),
      color: "#0f1115", weight: 1, fillColor: COL[f.properties.stratum] || "#6b7280", fillOpacity: .9 }),
    onEachFeature: (f, l) => { l.on("mouseover click", () => srcInfo(f.properties)); l.bindTooltip(`${f.properties.place || ""} ${f.properties.country}`); } });
  layers.pairs = L.geoJSON(p, { pointToLayer: (f, ll) => L.circleMarker(ll, {
      radius: 4, weight: .5, color: "#0f1115", fillOpacity: .9,
      fillColor: f.properties.det == null ? "#3a3f4b" : (f.properties.det ? "#f2a600" : "#6b7280") }),
    onEachFeature: (f, l) => l.on("mouseover click", () => pairInfo(f.properties)) });
  document.querySelectorAll("#layers button").forEach(b => b.onclick = () => {
    show(b.dataset.l); if (b.dataset.l === "pairs") map.fitWorld({ maxZoom: 2 }); else map.fitBounds([[34, -11], [60, 40]]); });
  show("src");
});
</script>
</body>
</html>
"""

if __name__ == "__main__":
    main()
