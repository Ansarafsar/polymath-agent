"""FastAPI endpoints.

  GET  /health
  GET  /domains
  POST /research              -> full result (mode: "multi" | "baseline")
  GET  /research/stream       -> Server-Sent Events, one event per agent step
  GET  /                      -> minimal HTML demo client
"""

from __future__ import annotations

import json
from functools import lru_cache

import anyio
from fastapi import FastAPI
from fastapi.responses import HTMLResponse
from pydantic import BaseModel
from sse_starlette.sse import EventSourceResponse

from polymath.domains.loader import list_domains
from polymath.pipeline import Pipeline

app = FastAPI(title="Polymath", version="0.1.0")


@lru_cache(maxsize=16)
def _pipeline(domain: str) -> Pipeline:
    # Cached so the corpus is ingested once per domain, not per request.
    return Pipeline.create(domain)


class ResearchRequest(BaseModel):
    query: str
    domain: str = "logistics"
    mode: str = "multi"  # "multi" | "baseline"


@app.get("/health")
def health() -> dict:
    return {"status": "ok"}


@app.get("/domains")
def domains() -> dict:
    return {"domains": list_domains()}


@app.post("/research")
def research(req: ResearchRequest) -> dict:
    pipe = _pipeline(req.domain)
    result = pipe.run_baseline(req.query) if req.mode == "baseline" else pipe.run(req.query)
    return {
        "query": result.query,
        "report": result.report,
        "citations": result.citations,
        "sub_questions": result.sub_questions,
        "metrics": result.metrics,
    }


@app.get("/research/stream")
async def research_stream(query: str, domain: str = "logistics"):
    pipe = _pipeline(domain)

    async def event_gen():
        gen = pipe.stream(query)
        while True:
            try:
                ev = await anyio.to_thread.run_sync(next, gen)
            except StopIteration:
                break
            yield {"event": ev["type"], "data": json.dumps(ev)}

    return EventSourceResponse(event_gen())


@app.get("/", response_class=HTMLResponse)
def index() -> str:
    return _INDEX_HTML


_INDEX_HTML = """<!doctype html>
<html><head><meta charset="utf-8"><title>Polymath</title>
<style>
 body{font:15px/1.5 system-ui,sans-serif;max-width:760px;margin:2rem auto;padding:0 1rem}
 input,select,button{font:inherit;padding:.4rem}
 #log div{padding:.2rem .4rem;border-left:3px solid #4a90d9;margin:.3rem 0;background:#f4f8fc}
 pre{white-space:pre-wrap;background:#0f1117;color:#e6e6e6;padding:1rem;border-radius:6px}
</style></head><body>
<h1>Polymath — domain-agnostic deep research</h1>
<p>
 <select id="domain"></select>
 <input id="q" size="40" placeholder="Ask a research question..."
        value="How should we reduce freight cost without hurting service levels?">
 <button onclick="go()">Research</button>
</p>
<div id="log"></div>
<pre id="report"></pre>
<script>
fetch('/domains').then(r=>r.json()).then(d=>{
  document.getElementById('domain').innerHTML =
    d.domains.map(x=>`<option>${x}</option>`).join('');
});
function go(){
  const log=document.getElementById('log'), rep=document.getElementById('report');
  log.innerHTML=''; rep.textContent='';
  const q=encodeURIComponent(document.getElementById('q').value);
  const dom=encodeURIComponent(document.getElementById('domain').value);
  const es=new EventSource(`/research/stream?query=${q}&domain=${dom}`);
  es.addEventListener('step',e=>{
    const d=JSON.parse(e.data);
    log.insertAdjacentHTML('beforeend',`<div><b>${d.node}</b> ${JSON.stringify(d)}</div>`);
  });
  es.addEventListener('done',e=>{
    const d=JSON.parse(e.data);
    rep.textContent=d.report+"\\n\\n--- metrics ---\\n"+JSON.stringify(d.metrics,null,2);
    es.close();
  });
}
</script></body></html>"""
