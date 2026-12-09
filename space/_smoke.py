# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 pehmee

"""Deployment smoke test, second attempt.

The first attempt established the thing that mattered: `@spaces.GPU` CANNOT wrap
a `server_functions` target. ZeroGPU's wrapper expects a Gradio `Request`, but
the /component_server route hands it a raw Starlette request:

    spaces/zero/gradio.py:217 in execution_context
    AttributeError: 'Request' object has no attribute 'request'

So the split is forced, and it is a reasonable one:
  * `server_functions` -> data only, no GPU (instant, no queue)
  * `gr.api` endpoint   -> the GPU work, called from our own JS with fetch

This version checks that split works, and measures what the first run could not:
whether module state survives between GPU calls, which decides whether a 14.4 GB
model reloads on every single click.
"""

import json
import os
import time

import gradio as gr

try:
    import spaces
    GPU = spaces.GPU
    HAVE_SPACES = True
    SPACES_ERR = None
except Exception as e:
    HAVE_SPACES, SPACES_ERR = False, str(e)

    def GPU(*a, **k):
        if a and callable(a[0]):
            return a[0]
        return lambda f: f

CALLS = {"n": 0, "first_pid": None, "big_tensor_cached": False}

HTML = """
<div class="wrap">
  <h1>deployment smoke test</h1>
  <p class="sub">server_functions for data, gr.api for GPU. Run twice to test caching.</p>
  <button id="data" type="button" class="ghost">1. data path (no GPU)</button>
  <button id="gpu" type="button">2. GPU path</button>
  <pre id="out">idle</pre>
</div>
"""

CSS = """
.wrap { background: #05070a; color: #f2ede4; padding: 26px; border-radius: 12px;
        font-family: ui-monospace, SFMono-Regular, Menlo, monospace; }
h1 { font-size: 14px; letter-spacing: .14em; text-transform: uppercase; color: #8e93ff; margin: 0 0 6px; }
.sub { color: #8b93a7; font-size: 12px; margin: 0 0 18px; }
button { background: #f2ede4; color: #05070a; border: 0; border-radius: 6px; padding: 10px 16px;
         font: 700 12px ui-monospace, monospace; cursor: pointer; margin-right: 8px; }
button.ghost { background: transparent; color: #8b93a7; border: 1px solid #222a38; }
pre { margin-top: 18px; color: #c9d1e2; font-size: 12px; line-height: 1.65; white-space: pre-wrap;
      background: #0a0e15; border: 1px solid #1a2230; border-radius: 8px; padding: 14px; }
"""

JS = r"""
const out = element.querySelector('#out');
const ROOT = (window.gradio_config && window.gradio_config.root) || '';

function show(label, t0, obj) {
  out.textContent = label + '  (' + Math.round(performance.now() - t0) + ' ms)\n\n'
    + Object.keys(obj).map(function (k) { return k.padEnd(24) + ' : ' + JSON.stringify(obj[k]); }).join('\n');
}

// Gradio's two-step API: POST returns an event_id, GET streams the result.
async function callApi(name, args) {
  const post = await fetch(ROOT + '/gradio_api/call/' + name, {
    method: 'POST', headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ data: args })
  });
  if (!post.ok) { throw new Error('POST ' + post.status + ' ' + (await post.text()).slice(0, 300)); }
  const eid = (await post.json()).event_id;
  const res = await fetch(ROOT + '/gradio_api/call/' + name + '/' + eid);
  const text = await res.text();
  let payload = null, errored = null;
  text.split('\n').forEach(function (line) {
    if (line.indexOf('event: error') === 0) { errored = 'stream reported error'; }
    if (line.indexOf('data: ') === 0) {
      try { const d = JSON.parse(line.slice(6)); if (d !== null) { payload = d; } } catch (e) {}
    }
  });
  if (errored && payload === null) { throw new Error(errored + '\n' + text.slice(0, 500)); }
  return Array.isArray(payload) ? payload[0] : payload;
}

element.querySelector('#data').addEventListener('click', async function () {
  out.textContent = 'calling server_functions...';
  const t0 = performance.now();
  try { show('data path OK', t0, await server.data_only()); }
  catch (e) { out.textContent = 'data path FAILED\n' + (e.message || e); }
});

element.querySelector('#gpu').addEventListener('click', async function () {
  out.textContent = 'calling gr.api on GPU... a cold ZeroGPU queue takes a while';
  const t0 = performance.now();
  try { show('GPU path OK', t0, await callApi('diagnose', [])); }
  catch (e) { out.textContent = 'GPU path FAILED\n' + (e.message || e); }
});
"""


def data_only():
    """No GPU. This is the path the atlas, examples and specificity table use."""
    return {"ok": True, "spaces_importable": HAVE_SPACES,
            "zero_gpu_env": os.environ.get("SPACES_ZERO_GPU"),
            "note": "server_functions cannot be GPU-decorated"}


@GPU(duration=120)
def diagnose() -> dict:
    # gr.api builds its output schema from the return annotation; without one the
    # endpoint answers with an empty list. Also logged, so the Space's own logs
    # record the answer even if serialisation goes wrong.
    import torch
    CALLS["n"] += 1
    pid = os.getpid()
    if CALLS["first_pid"] is None:
        CALLS["first_pid"] = pid

    info = {
        "call_number": CALLS["n"],
        "module_state_survives": CALLS["n"] > 1,
        "pid": pid,
        "pid_matches_first_call": pid == CALLS["first_pid"],
        "torch_version": torch.__version__,
        "cuda_available": torch.cuda.is_available(),
        "spaces_importable": HAVE_SPACES,
    }
    if SPACES_ERR:
        info["spaces_import_error"] = SPACES_ERR[:200]
    if torch.cuda.is_available():
        info["device"] = torch.cuda.get_device_name(0)
        info["vram_gb"] = round(torch.cuda.get_device_properties(0).total_memory / 1e9, 1)
        # 2 GB of bf16 onto the card, to estimate what 14.4 GB of weights will cost.
        t0 = time.perf_counter()
        x = torch.zeros(10 ** 9, dtype=torch.bfloat16, device="cuda")
        torch.cuda.synchronize()
        info["seconds_for_2gb_alloc"] = round(time.perf_counter() - t0, 2)
        del x
        torch.cuda.empty_cache()
    print("[smoke] " + json.dumps(info), flush=True)
    return info


with gr.Blocks(title="smoke test", fill_width=True) as demo:
    gr.HTML(html_template=HTML, css_template=CSS, js_on_load=JS,
            server_functions=[data_only], apply_default_css=False)
    gr.api(diagnose, api_name="diagnose")

if __name__ == "__main__":
    demo.launch(
        css="footer{display:none!important} "
            ".gradio-container,body,gradio-app{background:#05070a!important}",
    )
