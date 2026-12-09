# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 pehmee

"""Smallest app that proves the Gradio 6 custom-component mechanism before the
real UI is ported onto it. Checks four things at once:

  1. html_template renders my own markup with apply_default_css=False
  2. css_template scoping actually styles it
  3. js_on_load can reach the DOM and draw to a canvas
  4. server_functions round-trips to Python and back

Run:  .venv-space\\Scripts\\python.exe space\\_probe.py
"""

import gradio as gr

HTML = """
<div class="wrap">
  <h1 id="title">probe</h1>
  <canvas id="cv" width="360" height="120"></canvas>
  <button id="go" type="button">call python</button>
  <pre id="out">js_on_load did not run</pre>
</div>
"""

CSS = """
.wrap { background: #05070a; color: #f2ede4; padding: 20px; border-radius: 10px;
        font-family: ui-monospace, monospace; }
h1 { font-size: 15px; letter-spacing: .1em; text-transform: uppercase; color: #8e93ff; }
canvas { display: block; background: #0a0e15; border: 1px solid #222a38; border-radius: 6px; }
button { margin-top: 12px; background: #f2ede4; color: #05070a; border: 0; border-radius: 6px;
         padding: 9px 14px; font: 700 12px ui-monospace, monospace; cursor: pointer; }
pre { color: #8b93a7; font-size: 12px; white-space: pre-wrap; }
"""

JS = """
const out = element.querySelector('#out');
const cv = element.querySelector('#cv');
const ctx = cv.getContext('2d');
ctx.fillStyle = '#8e93ff';
for (let i = 0; i < 300; i++) {
  ctx.fillRect(Math.random() * 360, Math.random() * 120, 2, 2);
}
out.textContent = 'js_on_load ran; canvas drawn; server not called yet';
element.querySelector('#go').addEventListener('click', async () => {
  out.textContent = 'calling python...';
  try {
    const r = await server.probe_predict({ gene: 'MYC', n: 3 });
    out.textContent = 'python returned: ' + JSON.stringify(r);
  } catch (e) {
    out.textContent = 'server call FAILED: ' + (e && e.message ? e.message : String(e));
  }
});
"""


def probe_predict(payload):
    """Round-trip target. Returns a dict so JSON handling is exercised too."""
    gene = (payload or {}).get("gene", "?")
    n = (payload or {}).get("n", 0)
    return {"ok": True, "echo": gene, "doubled": n * 2, "genes": [f"{gene}{i}" for i in range(n)]}


with gr.Blocks(title="probe", fill_width=True) as demo:
    gr.HTML(
        html_template=HTML,
        css_template=CSS,
        js_on_load=JS,
        server_functions=[probe_predict],
        apply_default_css=False,
    )

if __name__ == "__main__":
    demo.launch(server_name="127.0.0.1", server_port=8801, quiet=True)
