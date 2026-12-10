# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 pehmee

"""CellGemma Atlas — the Space.

Everything the page needs goes through `gr.api`, called from our own JavaScript.
`gr.HTML(server_functions=...)` looks like the natural fit and is NOT usable
here: on a ZeroGPU Space the `spaces` package wraps *every* server function in
its execution context, GPU-decorated or not, and that context expects a Gradio
`Request` while the /component_server route hands it a raw Starlette one:

    spaces/zero/gradio.py:137 in wrapper -> :217 in execution_context
    AttributeError: 'Request' object has no attribute 'request'

This only shows up on a real ZeroGPU Space; with `spaces` absent, as it is in
local testing, server_functions work perfectly. So both the data call and the
GPU call use `gr.api`, which is verified working here.

Also measured here rather than assumed: module state survives between GPU calls
(same pid across calls), so the 14.4 GB model loads once and stays loaded; and
the image ships torch 2.13.0+cu130, which is why requirements.txt pins no torch.

Errors are returned inside the payload, never raised: a raised exception reaches
the browser as `event: error, data: {"error": null}` with the message stripped,
and an instrument that cannot say why it refused is not an instrument.
"""

from __future__ import annotations

import json
import time
import traceback

import gradio as gr

import engine

try:
    import spaces
    GPU = spaces.GPU
except Exception:  # running anywhere that is not a ZeroGPU Space
    def GPU(*a, **k):
        if a and callable(a[0]):
            return a[0]
        return lambda f: f


# ----------------------------------------------------------------- data path
def get_bundle(payload: dict) -> dict:
    """Everything the page draws before anyone touches the GPU.

    The unused argument is deliberate: gr.api refuses a parameter without a type
    hint, and refuses to build an endpoint it cannot describe.
    """
    try:
        return {"ok": True, **engine.bundle()}
    except Exception as e:
        return {"ok": False, "error": f"{type(e).__name__}: {e}"}


# ------------------------------------------------------------------ GPU path
@GPU(duration=120)
def predict(payload: dict) -> dict:
    # Measured on this Space: 49 s including the one-off model load, 40 s of it
    # generation. Asking for more than needed only makes the request harder to
    # schedule against the account's ZeroGPU quota.
    t0 = time.perf_counter()
    try:
        out = engine.run(payload or {})
        out["ok"] = True
        out["total_seconds"] = round(time.perf_counter() - t0, 2)
        return out
    except ValueError as e:
        # Expected refusals: unknown gene, dataset with no baseline cells.
        return {"ok": False, "error": str(e), "kind": "refused"}
    except Exception as e:
        traceback.print_exc()
        return {"ok": False, "error": f"{type(e).__name__}: {e}", "kind": "failed"}


# ---------------------------------------------------------------------- page
HTML = """
<div class="app">
  <header>
    <div class="mark">CELLGEMMA <span>ATLAS</span></div>
    <p class="lede">Every human gene is one token in this model's vocabulary.
       This is the geometry it learned over them, and what happens to it when you
       perturb a cell.</p>
    <div class="stat" id="stat">loading the atlas...</div>
  </header>

  <div class="shell">
    <aside>
      <section>
        <h2>Recorded runs</h2>
        <p class="hint">Genuine outputs from an RTX 5090, stored with their seeds.
           They load instantly and need no GPU.</p>
        <div id="runs" class="runs"></div>
      </section>

      <section>
        <h2>Run it live</h2>
        <p class="hint">Uses ZeroGPU. The model is 14.4 GB in bfloat16; the first
           call of a session also pays for loading it.</p>
        <label>Baseline cells</label>
        <select id="ds"></select>
        <div class="note" id="dshint"></div>
        <div id="kind" class="seg">
          <button type="button" data-k="crispr" aria-pressed="true">CRISPR</button>
          <button type="button" data-k="drug" aria-pressed="false">Drug</button>
        </div>
        <div id="f-genes">
          <label>Gene(s) to knock down</label>
          <input id="genes" value="MYC" spellcheck="false">
        </div>
        <div id="f-drug" hidden>
          <label>Compound</label>
          <input id="drug" value="Panobinostat" spellcheck="false">
          <label>SMILES</label>
          <input id="smiles" value="CC1=CC2=C(C=C1)NC=C2CCNCC3=CC=C(C=C3)/C=C/C(=O)NO" spellcheck="false">
          <label>Concentration</label>
          <input id="conc" value="0.5 uM" spellcheck="false">
        </div>
        <button id="run" class="go" type="button">Run prediction</button>
        <div class="note" id="runhint"></div>
      </section>
    </aside>

    <main>
      <div class="legend">
        <span class="k up">up</span><span class="k down">down</span>
        <span class="k none">not moved</span>
        <span class="counts" id="counts"></span>
        <span class="status" id="status">loading</span>
      </div>
      <div class="canvas-wrap">
        <canvas id="field"></canvas>
        <div id="tip" class="tip"></div>
      </div>
      <div class="caption" id="caption">
        One point is one gene, placed by t-SNE over the model's own token
        embeddings. Nothing is highlighted until a perturbation is loaded.
      </div>
    </main>
  </div>

  <div id="results" hidden>
    <div class="meta" id="meta"></div>
    <div class="hint" id="signnote"></div>
    <table class="progs">
      <thead><tr><th>Transcriptional programme</th><th class="num">Touched</th>
      <th class="num">Mean LFC</th><th>Direction</th><th>Genes</th></tr></thead>
      <tbody id="progs"></tbody>
    </table>
    <div class="warn" id="warn"></div>
  </div>

  <section class="trust">
    <h2>How far to trust this</h2>
    <div class="grid" id="trust"></div>
  </section>
</div>
"""

CSS = """
.app { --bg:#05070a; --ink:#f2ede4; --dim:#8b93a7; --line:#1a2230; --acc:#8e93ff;
       --up:#ff9a5a; --down:#5ab6ff;
       background:var(--bg); color:var(--ink); padding:28px 24px 40px; border-radius:14px;
       font-family:ui-sans-serif,system-ui,-apple-system,"Segoe UI",sans-serif; line-height:1.55; }
.app * { box-sizing:border-box; }
header { max-width:720px; margin-bottom:26px; }
.mark { font:800 13px/1 ui-monospace,SFMono-Regular,Menlo,monospace; letter-spacing:.22em; color:var(--acc); }
.mark span { color:var(--dim); }
.lede { font-size:19px; margin:14px 0 10px; color:var(--ink); }
.stat { font:500 12px ui-monospace,monospace; color:var(--dim); letter-spacing:.04em; }
.shell { display:grid; grid-template-columns:302px minmax(0,1fr); gap:22px; align-items:start; }
aside section { border:1px solid var(--line); border-radius:11px; padding:15px; margin-bottom:14px; background:#070b11; }
aside h2 { font:700 11px ui-monospace,monospace; letter-spacing:.16em; text-transform:uppercase;
           color:var(--acc); margin:0 0 7px; }
.hint { font-size:12px; color:var(--dim); margin:0 0 12px; }
label { display:block; font:600 11px ui-monospace,monospace; letter-spacing:.08em;
        text-transform:uppercase; color:var(--dim); margin:11px 0 5px; }
select,input { width:100%; background:#0a0e15; color:var(--ink); border:1px solid var(--line);
               border-radius:7px; padding:9px 10px; font:400 13px ui-monospace,monospace; }
select:focus,input:focus { outline:none; border-color:var(--acc); }
.note { font-size:11.5px; color:var(--dim); margin-top:7px; min-height:15px; }
.seg { display:flex; gap:6px; margin-top:12px; }
.seg button { flex:1; background:transparent; color:var(--dim); border:1px solid var(--line);
              border-radius:7px; padding:8px; font:700 11px ui-monospace,monospace;
              letter-spacing:.1em; cursor:pointer; }
.seg button[aria-pressed=true] { background:var(--ink); color:var(--bg); border-color:var(--ink); }
.go { width:100%; margin-top:14px; background:var(--ink); color:var(--bg); border:0; border-radius:7px;
      padding:11px; font:800 12px ui-monospace,monospace; letter-spacing:.12em; cursor:pointer; }
.go:disabled { opacity:.45; cursor:default; }
.runs { display:flex; flex-direction:column; gap:6px; }
.runs button { text-align:left; background:#0a0e15; border:1px solid var(--line); border-radius:8px;
               padding:9px 11px; color:var(--ink); cursor:pointer; font-size:12px; line-height:1.45; }
.runs button:hover { border-color:var(--acc); }
.runs button[aria-pressed=true] { border-color:var(--acc); background:#0d1220; }
.runs b { display:block; font-size:12.5px; margin-bottom:2px; }
.runs i { color:var(--dim); font-style:normal; font-size:11.5px; }
.legend { display:flex; align-items:center; gap:14px; flex-wrap:wrap; margin-bottom:9px;
          font:500 11.5px ui-monospace,monospace; color:var(--dim); }
.k::before { content:""; display:inline-block; width:8px; height:8px; border-radius:50%;
             margin-right:6px; vertical-align:middle; }
.k.up::before { background:var(--up); } .k.down::before { background:var(--down); }
.k.none::before { background:#2d3647; }
.counts { margin-left:auto; }
.status { border:1px solid var(--line); border-radius:999px; padding:3px 10px; letter-spacing:.1em; }
.status.ready { color:#7ee0a8; border-color:#1d4433; }
.status.busy { color:var(--acc); border-color:#2a2f66; }
.status.err { color:#ff8e8e; border-color:#4a2222; }
.canvas-wrap { position:relative; border:1px solid var(--line); border-radius:11px; overflow:hidden;
               background:#060910; }
canvas { display:block; width:100%; height:clamp(380px,66vh,760px); touch-action:pan-y; }
.tip { position:absolute; transform:translate(-50%,-180%); background:#0d1220; border:1px solid var(--acc);
       border-radius:6px; padding:4px 8px; font:600 12px ui-monospace,monospace; pointer-events:none;
       opacity:0; transition:opacity .12s; white-space:nowrap; }
.tip .lfc.up { color:var(--up); } .tip .lfc.down { color:var(--down); }
.caption { font-size:12.5px; color:var(--dim); margin-top:9px; max-width:760px; }
#results { margin-top:26px; }
.meta { display:flex; flex-wrap:wrap; gap:18px; font:500 12px ui-monospace,monospace;
        color:var(--dim); padding-bottom:14px; border-bottom:1px solid var(--line); }
.meta b { color:var(--ink); font-weight:700; margin-left:5px; }
.progs { width:100%; border-collapse:collapse; margin-top:4px; font-size:13px; }
.progs th { text-align:left; font:700 10.5px ui-monospace,monospace; letter-spacing:.13em;
            text-transform:uppercase; color:var(--dim); padding:12px 10px 8px; border-bottom:1px solid var(--line); }
.progs td { padding:11px 10px; border-bottom:1px solid #121926; vertical-align:top; }
.progs .num { text-align:right; font-family:ui-monospace,monospace; }
.progs .g span { font:600 11.5px ui-monospace,monospace; margin-right:5px; }
.progs .g .u { color:var(--up); } .progs .g .d { color:var(--down); }
.dir { display:inline-block; position:relative; width:70px; height:7px; background:#111826;
       border-radius:4px; vertical-align:middle; }
.dir span { position:absolute; top:0; height:7px; border-radius:4px; }
.empty { color:var(--dim); text-align:center; padding:22px; }
.warn { font-size:12.5px; color:var(--dim); margin-top:14px; max-width:860px; }
.warn b { color:var(--ink); }
.trust { margin-top:34px; border-top:1px solid var(--line); padding-top:22px; }
.trust h2 { font:700 11px ui-monospace,monospace; letter-spacing:.16em; text-transform:uppercase;
            color:var(--acc); margin:0 0 14px; }
.grid { display:grid; grid-template-columns:repeat(auto-fit,minmax(248px,1fr)); gap:14px; }
.card { border:1px solid var(--line); border-radius:11px; padding:15px; background:#070b11; }
.card h3 { font-size:13px; margin:0 0 7px; }
.card p { font-size:12.5px; color:var(--dim); margin:0 0 10px; }
.card .row { display:flex; justify-content:space-between; font:500 12px ui-monospace,monospace;
             padding:4px 0; border-top:1px solid #121926; }
.card .row b { color:var(--ink); font-weight:700; }
.card .row.good b { color:#7ee0a8; } .card .row.bad b { color:#ff9a5a; }
@media (max-width:980px) { .shell { grid-template-columns:1fr; } }
"""

JS = r"""
const $ = function (s) { return element.querySelector(s); };
const ROOT = (window.gradio_config && window.gradio_config.root) || '';
const S = { atlas: null, pred: null, hover: -1, bundle: null };

function b64(b) { const s = atob(b), o = new Uint8Array(s.length);
  for (let i = 0; i < s.length; i++) { o[i] = s.charCodeAt(i); } return o; }
function i16(b) { const y = b64(b); return new Int16Array(y.buffer, y.byteOffset, y.byteLength / 2); }
function u8(b) { return b64(b); }
function setStatus(t, c) { const s = $('#status'); s.textContent = t; s.className = 'status ' + (c || ''); }

// Gradio's API is two steps: POST gives an event_id, GET streams the result.
async function callApi(name, args) {
  const post = await fetch(ROOT + '/gradio_api/call/' + name, {
    method: 'POST', headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ data: args })
  });
  if (!post.ok) { throw new Error('HTTP ' + post.status + ' ' + (await post.text()).slice(0, 200)); }
  const eid = (await post.json()).event_id;
  const text = await (await fetch(ROOT + '/gradio_api/call/' + name + '/' + eid)).text();
  let payload = null, sawError = false;
  text.split('\n').forEach(function (line) {
    if (line.indexOf('event: error') === 0) { sawError = true; }
    if (line.indexOf('data: ') === 0) {
      try { const d = JSON.parse(line.slice(6)); if (d !== null) { payload = d; } } catch (e) {}
    }
  });
  const v = Array.isArray(payload) ? payload[0] : payload;
  if (v === null || v === undefined) {
    throw new Error(sawError
      ? 'The GPU call failed before it could answer. A cold ZeroGPU queue or a timed-out model load is the usual cause; try again.'
      : 'Empty response from the server.');
  }
  return v;
}

// ---------------------------------------------------------------- canvas
const cv = $('#field'), ctx = cv.getContext('2d');
const base = document.createElement('canvas'), bctx = base.getContext('2d');
let W = 0, H = 0, dpr = 1, cx = 0, cy = 0, side = 0, xy = null, abu = null;

function measure() {
  dpr = Math.min(window.devicePixelRatio || 1, 2);
  W = Math.max(320, cv.clientWidth); H = Math.max(360, cv.clientHeight);
  cv.width = base.width = Math.round(W * dpr);
  cv.height = base.height = Math.round(H * dpr);
  side = Math.min(W, H) * 0.94; cx = W / 2; cy = H / 2;
}
function px(i) { return cx + (xy[i * 2] / 32767) * side / 2; }
function py(i) { return cy + (xy[i * 2 + 1] / 32767) * side / 2; }

// The unperturbed field is static, so it is painted once to an offscreen canvas
// and blitted; only the moved genes are redrawn per frame.
function paintBase() {
  bctx.setTransform(1, 0, 0, 1, 0, 0);
  bctx.clearRect(0, 0, base.width, base.height);
  bctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  bctx.fillStyle = 'rgba(104,120,148,0.55)';
  const n = S.atlas.n;
  for (let i = 0; i < n; i++) { bctx.fillRect(px(i) - 0.65, py(i) - 0.65, 1.3, 1.3); }
}

const BUCKETS = 12;
function render() {
  ctx.setTransform(1, 0, 0, 1, 0, 0);
  ctx.clearRect(0, 0, cv.width, cv.height);
  ctx.drawImage(base, 0, 0);
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  if (!S.pred) { return; }
  const moved = S.pred.atlas.moved;
  let max = 0, k;
  for (k = 0; k < moved.length; k++) { max = Math.max(max, Math.abs(moved[k].lfc)); }
  max = max || 1;
  ctx.globalCompositeOperation = 'lighter';
  // One fillStyle per bucket instead of per point: 350 style changes would stall.
  for (let b = 0; b < BUCKETS; b++) {
    const lo = b / BUCKETS, hi = (b + 1) / BUCKETS;
    for (let dir = 0; dir < 2; dir++) {
      ctx.beginPath(); let any = false;
      for (k = 0; k < moved.length; k++) {
        const m = moved[k], t = Math.abs(m.lfc) / max;
        if (t < lo || t >= hi) { continue; }
        if ((m.lfc > 0 ? 0 : 1) !== dir) { continue; }
        const r = 1.4 + t * 3.6;
        ctx.moveTo(px(m.i) + r, py(m.i));
        ctx.arc(px(m.i), py(m.i), r, 0, 6.2832);
        any = true;
      }
      if (any) {
        const a = (0.3 + 0.65 * ((lo + hi) / 2)).toFixed(3);
        ctx.fillStyle = (dir === 0 ? 'rgba(255,154,90,' : 'rgba(90,182,255,') + a + ')';
        ctx.fill();
      }
    }
  }
  ctx.globalCompositeOperation = 'source-over';
  if (S.hover >= 0) {
    const h = moved[S.hover];
    ctx.strokeStyle = '#f2ede4'; ctx.lineWidth = 1.2;
    ctx.beginPath(); ctx.arc(px(h.i), py(h.i), 8, 0, 6.2832); ctx.stroke();
  }
}

cv.addEventListener('pointermove', function (ev) {
  if (!S.pred) { return; }
  const r = cv.getBoundingClientRect(), mx = ev.clientX - r.left, my = ev.clientY - r.top;
  const moved = S.pred.atlas.moved;
  let best = -1, bd = 14 * 14;
  for (let k = 0; k < moved.length; k++) {
    const dx = px(moved[k].i) - mx, dy = py(moved[k].i) - my, d = dx * dx + dy * dy;
    if (d < bd) { bd = d; best = k; }
  }
  if (best !== S.hover) { S.hover = best; render(); }
  const tip = $('#tip');
  if (best >= 0) {
    const m = moved[best];
    tip.innerHTML = '<b>' + m.gene + '</b> <span class="lfc ' + (m.lfc > 0 ? 'up' : 'down') + '">'
      + (m.lfc > 0 ? '+' : '') + m.lfc.toFixed(3) + '</span>';
    tip.style.left = px(m.i) + 'px'; tip.style.top = py(m.i) + 'px'; tip.style.opacity = '1';
  } else { tip.style.opacity = '0'; }
});
cv.addEventListener('pointerleave', function () {
  $('#tip').style.opacity = '0'; if (S.hover !== -1) { S.hover = -1; render(); }
});
let rt = null;
window.addEventListener('resize', function () {
  clearTimeout(rt);
  rt = setTimeout(function () { if (!S.atlas) { return; } measure(); paintBase(); render(); }, 180);
});

// ---------------------------------------------------------------- results
function show(d, label) {
  $('#results').hidden = false;
  const a = d.atlas;
  // "genes up" used to label n_up_unique, which is the count of genes the model
  // wrote with a "+". That is the direction of the residual from its own
  // mean-global prediction, not of expression: LFC adds the dataset's mean shift
  // on top (lfc = shift + residual) and the map is coloured by LFC, so the two
  // disagree for 15-41 % of genes in the recorded runs. Both are shown now.
  const mv = a.moved || [];
  const nUp = (typeof a.n_lfc_up === 'number') ? a.n_lfc_up
    : mv.filter(function (m) { return m.lfc > 0; }).length;
  const nDn = (typeof a.n_lfc_down === 'number') ? a.n_lfc_down
    : mv.filter(function (m) { return m.lfc < 0; }).length;
  $('#meta').innerHTML = [
    ['perturbation', (label || d.perturbation_text.split('\n')[0]).slice(0, 56)],
    ['model listed', d.n_up_unique + '+ / ' + d.n_down_unique + '−'],
    ['LFC up / down', nUp + ' / ' + nDn],
    ['placed on atlas', a.n_moved_total],
    ['prompt', d.prompt_tokens + ' tok'],
    ['generation', d.generate_seconds + ' s']
  ].map(function (p) { return p[0] + ' <b>' + p[1] + '</b>'; }).join('');
  $('#signnote').innerHTML = 'The two rows are not the same count. <b>Listed</b> is the sign '
    + 'the model wrote, the residual from its own mean-global prediction. <b>LFC</b> adds '
    + 'this dataset’s mean shift to that residual, and the map is coloured by LFC — so '
    + 'a gene can be listed + and still end up below control.'
    + (typeof a.n_listed_up_not_up === 'number'
       ? ' Here that is ' + a.n_listed_up_not_up + ' of the ' + a.n_moved_total + ' placed genes.'
       : '');

  const rows = d.programs || [];
  $('#progs').innerHTML = rows.length ? rows.map(function (p) {
    const w = Math.min(1, Math.abs(p.mean_lfc) / 0.6) * 35;
    const bar = '<span class="dir"><span style="'
      + (p.mean_lfc > 0 ? 'left:35px;background:var(--up)' : 'right:35px;background:var(--down)')
      + ';width:' + w.toFixed(1) + 'px"></span></span>';
    return '<tr><td><b>' + p.program + '</b><div style="color:var(--dim);font-size:12px">'
      + p.note + '</div></td>'
      + '<td class="num">' + p.n_moved + '/' + p.program_size + '</td>'
      + '<td class="num">' + (p.mean_lfc > 0 ? '+' : '') + p.mean_lfc.toFixed(3) + '</td>'
      + '<td>' + bar + ' <span style="font:500 11px ui-monospace,monospace;color:var(--dim)">'
      + p.n_up + '↑ ' + p.n_down + '↓ ' + (p.coherence >= 0.6 ? 'coherent' : 'mixed')
      + '</span></td>'
      + '<td class="g">' + p.top.slice(0, 6).map(function (t) {
          return '<span class="' + (t.lfc > 0 ? 'u' : 'd') + '">' + t.gene + '</span>';
        }).join(' ') + '</td></tr>';
  }).join('') : '<tr><td colspan="5" class="empty">No curated programme was moved by at least three genes.</td></tr>';

  const mixed = rows.filter(function (p) { return p.coherence < 0.3; });
  $('#warn').innerHTML =
    '<b>How to read this.</b> <i>Touched</i> is how much of a programme the model named at all; '
    + '<i>coherent</i> means its genes moved the same way. A programme with many genes moved but a '
    + 'near-zero mean is the model touching it without a direction, which is not a result.'
    + (mixed.length ? ' Here that applies to: <b>' + mixed.map(function (p) { return p.program; }).join(', ') + '</b>.' : '')
    + ' CellGemma is a statistical model of perturbation screens: these are hypotheses to test at '
    + 'the bench, not measurements.'
    + (a.n_not_in_atlas ? ' ' + a.n_not_in_atlas + ' moved genes are not in the atlas and are not drawn.' : '');
  $('#caption').textContent = 'Brighter and larger points moved further. Hover one to read its gene '
    + 'and log fold change. Everything dim is a gene the model did not name.';
}

// ---------------------------------------------------------------- trust panel
function num(x, d) { return (x === null || x === undefined) ? '--' : x.toFixed(d === undefined ? 3 : d); }
function buildTrust(B) {
  const v = B.atlas.validation, cards = [];
  const lift = (v.knn_kept_2d / v.random_floor);
  cards.push('<div class="card"><h3>Does the map keep real neighbours?</h3>'
    + '<p>Share of each gene’s true 20 nearest neighbours that survive the projection, '
    + 'against a random layout.</p>'
    + '<div class="row"><span>t-SNE 2D</span><b>' + (v.knn_kept_2d * 100).toFixed(1) + '%</b></div>'
    + '<div class="row"><span>PCA 3D</span><b>' + (v.knn_kept_pca3d * 100).toFixed(1) + '%</b></div>'
    + '<div class="row"><span>random layout</span><b>' + (v.random_floor * 100).toFixed(2) + '%</b></div>'
    + '<div class="row good"><span>t-SNE beats random by</span><b>' + lift.toFixed(0) + '×</b></div>'
    + '</div>');

  const c = v.compactness_2d, keys = Object.keys(c);
  cards.push('<div class="card"><h3>Which families actually resolve?</h3>'
    + '<p>Spread of a gene family on the map, as a fraction of the whole field. '
    + 'Below 1 is tighter than chance; at or above 1 the family does not resolve at all.</p>'
    + keys.map(function (k) {
        return '<div class="row ' + (c[k] < 0.75 ? 'good' : 'bad') + '"><span>' + k
          + '</span><b>' + num(c[k], 2) + '</b></div>'; }).join('')
    + '</div>');

  const pairs = B.specificity || [];
  const self = (B.controls && B.controls.noise || []).filter(function (r) { return r.kind === 'same perturbation'; });
  const drug = pairs.filter(function (p) { return p.a.indexOf('panobinostat') === 0 && p.b.indexOf('vehicle') === 0; });
  if (self.length) {
    // Averaging every cross-perturbation pair into one number would hide the
    // interesting half of this result, so the groups stay apart.
    const mean = function (rows) {
      return rows.reduce(function (s, r) { return s + (r.jaccard_up + r.jaccard_down) / 2; }, 0) / rows.length;
    };
    const byKind = function (k) { return (B.controls.noise || []).filter(function (r) { return r.kind === k; }); };
    const floor = mean(self);
    const vsVehicle = byKind('drug vs vehicle'), vsOther = byKind('two knockdowns');
    // Both comparisons now fall below the floor, so the honest reading is the
    // margin, not a pass/fail: a drug separates from its vehicle by about 7.5x,
    // two knockdowns by about 1.4x against MYC's own seed-to-seed spread. Stating
    // this as "one passes and one does not" was too strong once the dataset's mean
    // shift stopped being counted as shared signal.
    const mycFloor = self.filter(function (r) { return r.a.indexOf('myc') === 0; });
    cards.push('<div class="card"><h3>Is a prediction about the perturbation?</h3>'
      + '<p>Generation is sampled, so the same perturbation re-run at a new seed sets the noise '
      + 'floor. What matters is not whether a comparison clears that floor but by how much: '
      + 'a drug separates from its own vehicle by about seven times, two similar knockdowns '
      + 'by under two. Both clear it; only one clears it decisively.</p>'
      + '<div class="row"><span>same perturbation, new seed</span><b>' + num(floor) + '</b></div>'
      + (vsVehicle.length ? '<div class="row good"><span>a drug vs its own vehicle</span><b>'
          + num(mean(vsVehicle)) + ' &middot; ' + (floor / mean(vsVehicle)).toFixed(1)
          + '× below</b></div>' : '')
      + (vsOther.length ? '<div class="row"><span>MYC vs TP53 knockdown</span><b>'
          + num(mean(vsOther))
          + (mycFloor.length ? ' &middot; ' + (mean(mycFloor) / mean(vsOther)).toFixed(1)
             + '× below MYC’s own' : '') + '</b></div>' : '')
      + '<div class="row"><span>measure</span><b>Jaccard on residuals</b></div>'
      + '<p class="note">Compared on the residual from the model’s mean-global prediction. '
      + 'Raw LFC is that residual plus this dataset’s mean shift, which is identical in '
      + 'every run here, so comparing LFC counts a shared constant as agreement and inflates '
      + 'every number on both sides of the comparison.</p></div>');
  } else if (drug.length) {
    cards.push('<div class="card"><h3>Is a prediction about the perturbation?</h3>'
      + '<p>Panobinostat against its own DMSO vehicle, same dataset, same baseline cell, same seed.</p>'
      + '<div class="row"><span>overlap of up genes</span><b>' + num(drug[0].jaccard_up) + '</b></div>'
      + '<div class="row"><span>overlap of down genes</span><b>' + num(drug[0].jaccard_down) + '</b></div>'
      + '</div>');
  }

  cards.push('<div class="card"><h3>Every run is truncated</h3>'
    + '<p>At 700 tokens and again at 6000, generation used the budget down to the last token and '
    + 'stopped mid-list. Rank and list length are decoder inputs, so the budget is part of the '
    + 'method. Running MYC at both keeps the direction of every '
    + 'programme — proteostasis down, erythroid up — but reorders them and roughly doubles '
    + 'the erythroid effect. The biology survives; the exact numbers are budget-dependent.</p>'
    + '<div class="row"><span>budget used here</span><b>' + (B.max_new_tokens || 700) + ' tokens</b></div>'
    + '<div class="row"><span>700 tok yields</span><b>174 up / 174 down</b></div>'
    + '<div class="row"><span>6000 tok yields</span><b>979 up / 1247 down, 6.5 min</b></div>'
    + '<div class="row"><span>erythroid at 700 / 6000</span><b>+0.26 / +0.53</b></div>'
    + '<div class="row bad"><span>stopped on its own at either</span><b>no</b></div></div>');

  cards.push('<div class="card"><h3>What this map cannot tell you</h3>'
    + '<p>A tight island is evidence. Two genes drawn apart are evidence of nothing: the embedding '
    + 'space is close to orthogonal, so most true neighbours cannot survive two dimensions.</p>'
    + '<div class="row"><span>genes in sparse regions</span><b>' + v.genes_in_sparse_cells.toLocaleString('en-US') + '</b></div>'
    + '<div class="row"><span>islands found</span><b>' + v.n_islands + '</b></div>'
    + '<div class="row"><span>islands with a family label</span><b>' + v.n_labelled_islands + '</b></div>'
    + '</div>');

  $('#trust').innerHTML = cards.join('');
}

// ---------------------------------------------------------------- controls
function syncDataset() {
  const o = $('#ds').selectedOptions[0];
  $('#dshint').textContent = o ? o.dataset.note : '';
  setKind(o && o.dataset.kind === 'drug' ? 'drug' : 'crispr');
}
function setKind(k) {
  Array.prototype.forEach.call($('#kind').children, function (b) {
    b.setAttribute('aria-pressed', b.dataset.k === k ? 'true' : 'false');
  });
  $('#f-genes').hidden = k !== 'crispr';
  $('#f-drug').hidden = k !== 'drug';
}
Array.prototype.forEach.call($('#kind').children, function (b) {
  b.addEventListener('click', function () { setKind(b.dataset.k); });
});

function selectRun(i) {
  Array.prototype.forEach.call($('#runs').children, function (b, j) {
    b.setAttribute('aria-pressed', i === j ? 'true' : 'false');
  });
  const r = S.bundle.examples[i];
  S.pred = r.result; S.hover = -1; render(); show(r.result, r.title);
  setStatus('RECORDED', 'ready');
  $('#runhint').textContent = '';
  $('#warn').innerHTML = '<b>' + r.title + '.</b> ' + r.claim + ' <span style="color:var(--dim)">'
    + $('#warn').innerHTML + '</span>';
}

$('#run').addEventListener('click', async function () {
  const kind = $('#kind').querySelector('[aria-pressed=true]').dataset.k;
  const body = { dataset: $('#ds').value, kind: kind, cell_idx: 0, max_new_tokens: 700, seed: 11 };
  if (kind === 'crispr') {
    body.genes = $('#genes').value.split(',').map(function (s) { return s.trim(); }).filter(Boolean);
    if (!body.genes.length) { setStatus('NEED A GENE', 'err'); return; }
  } else {
    body.drug_name = $('#drug').value; body.smiles = $('#smiles').value; body.concentration = $('#conc').value;
  }
  $('#run').disabled = true;
  setStatus('ON ZEROGPU...', 'busy');
  $('#runhint').textContent = 'Generating the differential-expression list. The first call of a '
    + 'session also loads 14.4 GB of weights.';
  const t0 = performance.now();
  try {
    const d = await callApi('predict', [body]);
    if (!d.ok) { throw new Error(d.error || 'refused'); }
    Array.prototype.forEach.call($('#runs').children, function (b) { b.setAttribute('aria-pressed', 'false'); });
    S.pred = d; S.hover = -1; render(); show(d);
    setStatus('READY', 'ready');
    $('#runhint').textContent = 'Took ' + ((performance.now() - t0) / 1000).toFixed(1) + ' s end to end.';
  } catch (e) {
    setStatus('FAILED', 'err');
    $('#runhint').textContent = e.message || String(e);
  } finally {
    $('#run').disabled = false;
  }
});

// ---------------------------------------------------------------- boot
(async function () {
  let B;
  try { B = await callApi('bundle', [{}]); }
  catch (e) { B = { ok: false, error: e && e.message ? e.message : String(e) }; }
  if (!B || !B.ok) {
    $('#stat').textContent = 'Could not load the atlas: '
      + ((B && B.error) || 'the data call returned nothing. Check the Space logs.');
    setStatus('NO DATA', 'err');
    return;
  }
  S.bundle = B;
  xy = i16(B.atlas.xy2_i16);
  abu = u8(B.atlas.abundance_u8);
  S.atlas = { n: B.atlas.n_genes, symbols: B.atlas.symbols };
  measure(); paintBase(); render();

  $('#counts').textContent = B.atlas.n_genes.toLocaleString('en-US') + ' genes';
  $('#stat').textContent = B.atlas.n_genes.toLocaleString('en-US') + ' gene tokens · '
    + B.atlas.labels.length + ' labelled islands · live inference '
    + (B.gpu ? 'on ZeroGPU' : 'unavailable here');
  setStatus(B.gpu ? 'ZEROGPU' : 'NO GPU', B.gpu ? '' : 'err');

  const sel = $('#ds');
  B.datasets.forEach(function (x) {
    const o = document.createElement('option');
    o.value = x.id;
    o.textContent = x.name + (x.runnable ? '' : '  — no baseline cells');
    o.disabled = !x.runnable;
    o.dataset.kind = x.kind; o.dataset.note = x.note;
    sel.appendChild(o);
  });
  sel.value = 'k562'; syncDataset();
  sel.addEventListener('change', syncDataset);

  $('#runs').innerHTML = B.examples.map(function (r, i) {
    return '<button type="button" data-i="' + i + '" aria-pressed="false"><b>' + r.title
      + '</b><i>' + r.claim.slice(0, 96) + (r.claim.length > 96 ? '…' : '') + '</i></button>';
  }).join('');
  $('#runs').addEventListener('click', function (ev) {
    const b = ev.target.closest('button'); if (b) { selectRun(+b.dataset.i); }
  });

  buildTrust(B);
  if (B.examples.length) { selectRun(0); }
})();
"""

with gr.Blocks(title="CellGemma Atlas", fill_width=True) as demo:
    # No server_functions here: see the module docstring. Both calls are gr.api.
    gr.HTML(html_template=HTML, css_template=CSS, js_on_load=JS, apply_default_css=False)
    gr.api(get_bundle, api_name="bundle")
    gr.api(predict, api_name="predict")

if __name__ == "__main__":
    # The weights are fetched before any GPU window opens, because a ZeroGPU call
    # is time-boxed and a 14.4 GB download would not fit inside one. A failure
    # here must not take the recorded runs down with it.
    try:
        engine.prefetch()
    except Exception as e:
        print(f"[app] prefetch failed, live inference will retry on demand: {e}", flush=True)

    demo.launch(
        css="footer{display:none!important} "
            "body,gradio-app,.gradio-container{background:#05070a!important;max-width:none!important} "
            ".gradio-container{padding:0!important}",
    )
