from __future__ import annotations

import dataclasses
import html
import json
from pathlib import Path
from typing import Any, Sequence

from touchstone.models import Score, Trace
from touchstone.stats import GateVerdict, PairedComparison, SequentialGateResult


def _safe_json_for_script(payload: Any) -> str:
    raw = json.dumps(payload, ensure_ascii=False)
    return raw.replace("</", "<\\/").replace("\u2028", "\\u2028").replace("\u2029", "\\u2029")


def _build_case_diff_rows(
    baseline_traces: Sequence[Trace],
    baseline_scores: Sequence[Score],
    candidate_traces: Sequence[Trace],
    candidate_scores: Sequence[Score],
    *,
    baseline_target: str,
    candidate_target: str,
) -> list[dict[str, Any]]:
    b_trace_by_case: dict[str, Trace] = {}
    for t in baseline_traces:
        if t.target == baseline_target and t.case_id not in b_trace_by_case:
            b_trace_by_case[t.case_id] = t
    c_trace_by_case: dict[str, Trace] = {}
    for t in candidate_traces:
        if t.target == candidate_target and t.case_id not in c_trace_by_case:
            c_trace_by_case[t.case_id] = t

    b_scores_by_case: dict[str, list[Score]] = {}
    for s in baseline_scores:
        if s.target == baseline_target:
            b_scores_by_case.setdefault(s.case_id, []).append(s)
    c_scores_by_case: dict[str, list[Score]] = {}
    for s in candidate_scores:
        if s.target == candidate_target:
            c_scores_by_case.setdefault(s.case_id, []).append(s)

    shared_ids = sorted(set(b_trace_by_case) & set(c_trace_by_case))
    rows: list[dict[str, Any]] = []
    for cid in shared_ids:
        bt = b_trace_by_case[cid]
        ct = c_trace_by_case[cid]
        bs = b_scores_by_case.get(cid, [])
        cs = c_scores_by_case.get(cid, [])
        b_pass_rate = sum(s.passed for s in bs) / len(bs) if bs else 1.0
        c_pass_rate = sum(s.passed for s in cs) / len(cs) if cs else 1.0
        if b_pass_rate > c_pass_rate + 1e-9:
            flip = "regressed"
        elif c_pass_rate > b_pass_rate + 1e-9:
            flip = "improved"
        elif b_pass_rate >= 0.5:
            flip = "both_pass"
        else:
            flip = "both_fail"

        rows.append({
            "case_id": cid,
            "flip": flip,
            "prompt": bt.prompt,
            "baseline_pass_rate": round(b_pass_rate, 3),
            "candidate_pass_rate": round(c_pass_rate, 3),
            "baseline_output": bt.output or "",
            "candidate_output": ct.output or "",
            "baseline_error": bt.error,
            "candidate_error": ct.error,
            "baseline_ms": round(bt.duration_ms, 1),
            "candidate_ms": round(ct.duration_ms, 1),
            "baseline_tokens": bt.total_tokens,
            "candidate_tokens": ct.total_tokens,
            "baseline_docs": [d.id for d in bt.retrieved_documents],
            "candidate_docs": [d.id for d in ct.retrieved_documents],
            "baseline_tools": [
                {"tool": st.tool_name, "args": st.arguments, "status": st.status}
                for st in bt.agent_steps
            ],
            "candidate_tools": [
                {"tool": st.tool_name, "args": st.arguments, "status": st.status}
                for st in ct.agent_steps
            ],
            "baseline_state": bt.final_state,
            "candidate_state": ct.final_state,
            "baseline_scores": [
                {"scorer": s.scorer, "passed": s.passed, "details": s.details}
                for s in bs
            ],
            "candidate_scores": [
                {"scorer": s.scorer, "passed": s.passed, "details": s.details}
                for s in cs
            ],
        })

    order = {"regressed": 0, "improved": 1, "both_fail": 2, "both_pass": 3}
    rows.sort(key=lambda r: (order.get(r["flip"], 9), r["case_id"]))
    return rows


def render_trajectory_diff_html(
    *,
    title: str,
    baseline_label: str,
    candidate_label: str,
    baseline_traces: Sequence[Trace],
    baseline_scores: Sequence[Score],
    candidate_traces: Sequence[Trace],
    candidate_scores: Sequence[Score],
    comparisons: Sequence[PairedComparison] = (),
    gate_verdict: GateVerdict | None = None,
    gate_results: Sequence[SequentialGateResult] = (),
) -> str:
    """Render a self-contained static HTML trajectory diff & axial-coding tagger."""
    case_rows = _build_case_diff_rows(
        baseline_traces,
        baseline_scores,
        candidate_traces,
        candidate_scores,
        baseline_target=baseline_label,
        candidate_target=candidate_label,
    )
    payload = {
        "title": title,
        "baseline": baseline_label,
        "candidate": candidate_label,
        "verdict": gate_verdict,
        "comparisons": [dataclasses.asdict(c) for c in comparisons],
        "gate_results": [dataclasses.asdict(g) for g in gate_results],
        "cases": case_rows,
    }
    safe_title = html.escape(title)
    safe_json = _safe_json_for_script(payload)

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{safe_title}</title>
<style>
  :root {{
    --bg: #0f1117; --surface: #171a22; --surface-2: #1f2430; --border: #2c3344;
    --text: #e6eaf2; --muted: #9aa4b8; --pass: #22c55e; --fail: #ef4444;
    --warn: #f59e0b; --accent: #60a5fa;
  }}
  * {{ box-sizing: border-box; }}
  body {{ margin: 0; font-family: ui-sans-serif, system-ui, -apple-system, Segoe UI, Roboto, sans-serif;
         background: var(--bg); color: var(--text); line-height: 1.45; }}
  header {{ padding: 20px 28px; border-bottom: 1px solid var(--border); background: var(--surface);
            display: flex; justify-content: space-between; align-items: center; flex-wrap: wrap; gap: 12px; }}
  h1 {{ margin: 0; font-size: 20px; font-weight: 650; }}
  .subtitle {{ color: var(--muted); font-size: 13px; margin-top: 4px; }}
  .badge {{ display: inline-block; padding: 4px 10px; border-radius: 999px; font-size: 12px; font-weight: 700; }}
  .badge-PASS {{ background: rgba(34,197,94,.16); color: var(--pass); border: 1px solid rgba(34,197,94,.4); }}
  .badge-FAIL {{ background: rgba(239,68,68,.16); color: var(--fail); border: 1px solid rgba(239,68,68,.4); }}
  .badge-UNCERTAIN {{ background: rgba(245,158,11,.16); color: var(--warn); border: 1px solid rgba(245,158,11,.4); }}
  main {{ max-width: 1380px; margin: 0 auto; padding: 22px 28px 60px; }}
  .cards {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(230px, 1fr)); gap: 14px; margin-bottom: 22px; }}
  .card {{ background: var(--surface); border: 1px solid var(--border); border-radius: 10px; padding: 14px 16px; }}
  .card-label {{ font-size: 11px; text-transform: uppercase; letter-spacing: .06em; color: var(--muted); }}
  .card-val {{ font-size: 22px; font-weight: 700; margin-top: 4px; }}
  .card-sub {{ font-size: 12px; color: var(--muted); margin-top: 4px; }}
  .toolbar {{ display: flex; gap: 10px; flex-wrap: wrap; align-items: center; margin-bottom: 16px; }}
  button, select, input {{ background: var(--surface); color: var(--text); border: 1px solid var(--border);
                           border-radius: 7px; padding: 7px 12px; font-size: 13px; }}
  button {{ cursor: pointer; }}
  button:hover {{ border-color: var(--accent); }}
  button.active {{ background: var(--accent); color: #0b1020; border-color: var(--accent); font-weight: 600; }}
  .case {{ background: var(--surface); border: 1px solid var(--border); border-radius: 10px; margin-bottom: 16px; overflow: hidden; }}
  .case-head {{ padding: 12px 16px; background: var(--surface-2); display: flex; justify-content: space-between;
                align-items: center; gap: 12px; flex-wrap: wrap; border-bottom: 1px solid var(--border); }}
  .flip-regressed {{ color: var(--fail); font-weight: 700; }}
  .flip-improved {{ color: var(--pass); font-weight: 700; }}
  .flip-both_pass {{ color: var(--muted); }}
  .flip-both_fail {{ color: var(--warn); }}
  .grid-2 {{ display: grid; grid-template-columns: 1fr 1fr; gap: 1px; background: var(--border); }}
  @media (max-width: 860px) {{ .grid-2 {{ grid-template-columns: 1fr; }} }}
  .pane {{ background: var(--surface); padding: 14px 16px; }}
  .pane h3 {{ margin: 0 0 8px; font-size: 13px; color: var(--muted); text-transform: uppercase; letter-spacing: .05em; }}
  pre {{ background: #0b0d12; border: 1px solid var(--border); border-radius: 6px; padding: 10px;
         overflow-x: auto; font-size: 12px; white-space: pre-wrap; word-break: break-word; margin: 6px 0 10px; }}
  .tag-bar {{ padding: 10px 16px; border-top: 1px solid var(--border); display: flex; flex-wrap: wrap;
              gap: 8px; align-items: center; background: #13161e; }}
  .pill {{ padding: 3px 9px; border-radius: 999px; font-size: 12px; border: 1px solid var(--border);
           background: var(--surface); color: var(--muted); cursor: pointer; }}
  .pill.on {{ background: rgba(96,165,250,.22); border-color: var(--accent); color: var(--text); }}
  .note-input {{ flex: 1; min-width: 220px; padding: 5px 9px; font-size: 12px; }}
</style>
</head>
<body>
<header>
  <div>
    <h1>{safe_title}</h1>
    <div class="subtitle" id="subtitle"></div>
  </div>
  <div id="verdict-slot"></div>
</header>
<main>
  <section class="cards" id="summary-cards"></section>
  <section class="toolbar">
    <button data-filter="regressed" class="active">Regressed (Pass &rarr; Fail)</button>
    <button data-filter="improved">Improved (Fail &rarr; Pass)</button>
    <button data-filter="both_fail">Both Fail</button>
    <button data-filter="all">All Cases</button>
    <input id="search" type="search" placeholder="Filter by case ID or text..." />
    <button id="export-tags" style="margin-left:auto">Export Failure Taxonomy (JSON)</button>
    <button id="export-jsonl">Export Tagged Cases (JSONL)</button>
  </section>
  <section id="case-list"></section>
</main>
<script>
const DATA = {safe_json};
const PRESET_TAGS = ["tool-routing", "policy-violation", "hallucination", "format-drift", "context-rot", "loop-or-timeout"];
const STORAGE_KEY = "touchstone_tags_" + DATA.baseline + "__" + DATA.candidate;
let tagState = JSON.parse(localStorage.getItem(STORAGE_KEY) || "{{}}");
let activeFilter = "regressed";

function saveTags() {{ localStorage.setItem(STORAGE_KEY, JSON.stringify(tagState)); }}
function esc(s) {{ return String(s ?? "").replace(/[&<>"]/g, c => ({{"&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;"}}[c])); }}

document.getElementById("subtitle").textContent =
  `Baseline: ${{DATA.baseline}}  vs  Candidate: ${{DATA.candidate}}  •  ${{DATA.cases.length}} paired cases`;
if (DATA.verdict) {{
  document.getElementById("verdict-slot").innerHTML =
    `<span class="badge badge-${{esc(DATA.verdict)}}">GATE: ${{esc(DATA.verdict)}}</span>`;
}}

function renderCards() {{
  const el = document.getElementById("summary-cards");
  const cards = [];
  for (const c of DATA.comparisons) {{
    const sign = c.delta >= 0 ? "+" : "";
    cards.push(`<div class="card">
      <div class="card-label">${{esc(c.component)}} / ${{esc(c.scorer)}}</div>
      <div class="card-val">${{sign}}${{(c.delta*100).toFixed(1)}}%</div>
      <div class="card-sub">${{(c.baseline_rate*100).toFixed(1)}}% &rarr; ${{(c.candidate_rate*100).toFixed(1)}}% &bull; 95% CI [${{(c.ci_low*100).toFixed(1)}}%, ${{(c.ci_high*100).toFixed(1)}}%] &bull; p=${{c.p_value.toFixed(4)}}</div>
    </div>`);
  }}
  for (const g of DATA.gate_results) {{
    cards.push(`<div class="card">
      <div class="card-label">Sequential Gate &bull; ${{esc(g.scorer)}}</div>
      <div class="card-val"><span class="badge badge-${{esc(g.verdict)}}">${{esc(g.verdict)}}</span></div>
      <div class="card-sub">Cases: ${{g.cases_evaluated}}/${{g.total_cases}} (saved ${{g.calls_saved_pct.toFixed(1)}}%) &bull; CS [${{(g.cs_low*100).toFixed(1)}}%, ${{(g.cs_high*100).toFixed(1)}}%]</div>
    </div>`);
  }}
  const regCount = DATA.cases.filter(x => x.flip === "regressed").length;
  const impCount = DATA.cases.filter(x => x.flip === "improved").length;
  cards.push(`<div class="card">
    <div class="card-label">Paired Case Flips</div>
    <div class="card-val">${{regCount}} regressed / ${{impCount}} improved</div>
    <div class="card-sub">Tag failure modes below for axial coding</div>
  </div>`);
  el.innerHTML = cards.join("");
}}

function renderCases() {{
  const q = (document.getElementById("search").value || "").toLowerCase();
  let items = DATA.cases.filter(c => activeFilter === "all" || c.flip === activeFilter);
  if (q) items = items.filter(c => c.case_id.toLowerCase().includes(q) || c.prompt.toLowerCase().includes(q) || c.candidate_output.toLowerCase().includes(q));
  const container = document.getElementById("case-list");
  if (!items.length) {{
    container.innerHTML = `<div class="card"><div class="card-sub">No cases match filter "${{esc(activeFilter)}}". Try "All Cases".</div></div>`;
    return;
  }}
  container.innerHTML = items.map(c => {{
    const entry = tagState[c.case_id] || {{ tags: [], note: "" }};
    const pills = PRESET_TAGS.map(t => `<span class="pill ${{entry.tags.includes(t) ? "on" : ""}}" data-case="${{esc(c.case_id)}}" data-tag="${{esc(t)}}">${{esc(t)}}</span>`).join("");
    return `<article class="case">
      <div class="case-head">
        <div><strong>${{esc(c.case_id)}}</strong> &nbsp; <span class="flip-${{esc(c.flip)}}">${{esc(c.flip.toUpperCase())}}</span></div>
        <div class="card-sub">Baseline ${{(c.baseline_pass_rate*100).toFixed(0)}}% (${{c.baseline_ms}}ms) &rarr; Candidate ${{(c.candidate_pass_rate*100).toFixed(0)}}% (${{c.candidate_ms}}ms)</div>
      </div>
      <div style="padding:10px 16px; border-bottom:1px solid var(--border); font-size:13px;"><strong>Prompt:</strong> ${{esc(c.prompt)}}</div>
      <div class="grid-2">
        <div class="pane">
          <h3>Baseline (${{esc(DATA.baseline)}})</h3>
          <pre>${{esc(c.baseline_output || c.baseline_error || "(empty)")}}</pre>
          ${{c.baseline_tools.length ? `<div class="card-sub">Tools:</div><pre>${{esc(JSON.stringify(c.baseline_tools, null, 2))}}</pre>` : ""}}
          ${{Object.keys(c.baseline_state || {{}}).length ? `<div class="card-sub">Final State:</div><pre>${{esc(JSON.stringify(c.baseline_state, null, 2))}}</pre>` : ""}}
        </div>
        <div class="pane">
          <h3>Candidate (${{esc(DATA.candidate)}})</h3>
          <pre>${{esc(c.candidate_output || c.candidate_error || "(empty)")}}</pre>
          ${{c.candidate_tools.length ? `<div class="card-sub">Tools:</div><pre>${{esc(JSON.stringify(c.candidate_tools, null, 2))}}</pre>` : ""}}
          ${{Object.keys(c.candidate_state || {{}}).length ? `<div class="card-sub">Final State:</div><pre>${{esc(JSON.stringify(c.candidate_state, null, 2))}}</pre>` : ""}}
        </div>
      </div>
      <div class="tag-bar">
        <span class="card-sub">Failure tags:</span> ${{pills}}
        <input class="note-input" data-note-case="${{esc(c.case_id)}}" value="${{esc(entry.note || "")}}" placeholder="Axial-coding note..." />
      </div>
    </article>`;
  }}).join("");

  container.querySelectorAll(".pill").forEach(pill => pill.addEventListener("click", () => {{
    const cid = pill.dataset.case, tag = pill.dataset.tag;
    const entry = tagState[cid] || {{ tags: [], note: "" }};
    entry.tags = entry.tags.includes(tag) ? entry.tags.filter(x => x !== tag) : [...entry.tags, tag];
    tagState[cid] = entry; saveTags(); renderCases();
  }}));
  container.querySelectorAll(".note-input").forEach(inp => inp.addEventListener("input", () => {{
    const cid = inp.dataset.noteCase;
    const entry = tagState[cid] || {{ tags: [], note: "" }};
    entry.note = inp.value; tagState[cid] = entry; saveTags();
  }}));
}}

document.querySelectorAll(".toolbar button[data-filter]").forEach(btn => btn.addEventListener("click", () => {{
  document.querySelectorAll(".toolbar button[data-filter]").forEach(b => b.classList.remove("active"));
  btn.classList.add("active"); activeFilter = btn.dataset.filter; renderCases();
}}));
document.getElementById("search").addEventListener("input", renderCases);

function download(name, text, mime) {{
  const blob = new Blob([text], {{ type: mime }});
  const a = document.createElement("a"); a.href = URL.createObjectURL(blob); a.download = name; a.click();
}}
document.getElementById("export-tags").addEventListener("click", () => {{
  const counts = {{}};
  for (const v of Object.values(tagState)) for (const t of (v.tags || [])) counts[t] = (counts[t] || 0) + 1;
  download("failure-taxonomy.json", JSON.stringify({{ baseline: DATA.baseline, candidate: DATA.candidate, tag_counts: counts, cases: tagState }}, null, 2), "application/json");
}});
document.getElementById("export-jsonl").addEventListener("click", () => {{
  const lines = DATA.cases.filter(c => (tagState[c.case_id]?.tags?.length || c.flip === "regressed"))
    .map(c => JSON.stringify({{ id: c.case_id, prompt: c.prompt, expected: c.baseline_output, metadata: {{ failure_tags: tagState[c.case_id]?.tags || [], note: tagState[c.case_id]?.note || "" }} }}));
  download("regression-cases.jsonl", lines.join("\\n") + "\\n", "application/x-ndjson");
}});

renderCards();
if (!DATA.cases.some(c => c.flip === "regressed")) {{
  activeFilter = "all";
  document.querySelectorAll(".toolbar button[data-filter]").forEach(b => b.classList.toggle("active", b.dataset.filter === "all"));
}}
renderCases();
</script>
</body>
</html>
"""


def write_html_report(content: str, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content, encoding="utf-8")
