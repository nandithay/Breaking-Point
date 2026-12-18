"""Read-only local dashboard for runs, outcomes, and complete evidence."""

from html import escape
import json
from pathlib import Path
import subprocess
import sys
from typing import List

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import HTMLResponse

from .providers import load_env, missing_keys
from .runner import call_budget, load_report, summarize
from .storage import connect, list_runs


STYLE = """
<style>
:root{font-family:Inter,ui-sans-serif,system-ui,sans-serif;color:#182733;background:#f5f7f5}
*{box-sizing:border-box}body{margin:0}header{background:#142d2d;color:white;padding:30px max(20px,calc((100vw - 1100px)/2))}
header h1{margin:0;font-size:31px;letter-spacing:-.04em}header p{margin:6px 0 0;color:#c9d9d5}
main{max-width:1100px;margin:28px auto;padding:0 20px}h2{margin:28px 0 14px;font-size:19px}
.card{background:white;border:1px solid #dce4df;border-radius:14px;padding:20px;margin:18px 0;box-shadow:0 3px 15px #142d2d08}
.grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(180px,1fr));gap:12px}
.metric{background:#eef4ef;border-radius:10px;padding:17px}.metric strong{display:block;font-size:28px;color:#1e6153}.metric span{font-size:13px;color:#50615d}
table{border-collapse:collapse;width:100%;font-size:14px}th,td{text-align:left;padding:11px 9px;border-bottom:1px solid #e4ebe6;vertical-align:top}th{color:#536660;font-size:12px;text-transform:uppercase;letter-spacing:.05em}
a{color:#17634f;text-decoration:none}a:hover{text-decoration:underline}small,.muted{color:#667873}.pill{display:inline-block;padding:4px 9px;border-radius:100px;font-size:12px;font-weight:700}
.pass{background:#dff3e6;color:#11613c}.fail{background:#fce7e2;color:#a32e24}.other{background:#eeeaf9;color:#6243a1}
details{border:1px solid #e2e8e4;border-radius:10px;margin:10px 0;background:white}summary{cursor:pointer;padding:14px;font-weight:600}details>div{padding:0 15px 15px}
pre{white-space:pre-wrap;word-break:break-word;background:#f4f7f5;padding:13px;border-radius:8px;font-size:12px;line-height:1.5}
.turn{border-left:3px solid #b5d8c6;padding-left:12px;margin:13px 0}.turn.assistant{border-color:#d6c49d}
</style>
"""


def layout(title: str, body: str) -> str:
    return ("<!doctype html><html lang='en'><meta charset='utf-8'><link rel='icon' href='data:,'>"
            "<meta name='viewport' "
            "content='width=device-width, initial-scale=1'><title>" + escape(title) +
            "</title>" + STYLE + "<header><h1>BreakingPoint AI</h1><p>Small-scale conversational "
            "reliability experiment</p></header><main>" + body + "</main></html>")


def pill(outcome: str) -> str:
    style = "pass" if outcome == "pass" else "fail" if outcome == "constraint_failure" else "other"
    return "<span class='pill %s'>%s</span>" % (style, escape(outcome.replace("_", " ")))


def make_app(db_path: Path) -> FastAPI:
    app = FastAPI(title="BreakingPoint AI", description="Local pilot result viewer")
    project_root = Path(__file__).resolve().parent.parent
    db_path = db_path.resolve()
    active_process = None

    @app.post("/api/start")
    async def start_run(request: Request):
        nonlocal active_process
        if active_process is not None and active_process.poll() is None:
            raise HTTPException(409, "A pilot is already running")
        try:
            options = await request.json()
        except ValueError:
            options = {}
        if not isinstance(options, dict):
            raise HTTPException(400, "Invalid run options")
        selection = options.get("provider", "groq")
        if selection not in ("groq", "gemini", "both"):
            raise HTTPException(400, "Choose groq, gemini, or both")
        problem_count = options.get("problems", 1)
        if type(problem_count) is not int or problem_count not in (1, 2):
            raise HTTPException(400, "Choose one or two problems")
        providers: List[str] = ["groq", "gemini"] if selection == "both" else [selection]
        planned = call_budget(problem_count, 1, providers, ["addition", "revision"])
        load_env(project_root / ".env")
        absent = missing_keys(providers)
        if absent:
            raise HTTPException(400, "Missing keys in .env: " + ", ".join(absent))
        log_path = db_path.parent / "pilot.log"
        log_path.parent.mkdir(parents=True, exist_ok=True)
        with log_path.open("a", encoding="utf-8") as log:
            active_process = subprocess.Popen(
                [sys.executable, "-m", "breakingpoint", "run", "--db", str(db_path),
                 "--providers"] + providers + ["--problems", str(problem_count),
                                          "--max-calls", str(planned)],
                cwd=str(project_root), stdout=log, stderr=subprocess.STDOUT,
            )
        return {"status": "started", "pid": active_process.pid,
                "planned_calls": planned, "message": "Refresh in a few minutes to inspect the run."}

    @app.get("/", response_class=HTMLResponse)
    def index() -> str:
        connection = connect(db_path)
        try:
            runs = list_runs(connection)
        finally:
            connection.close()
        rows = "".join(
            "<tr><td><a href='/runs/%d'>Run %d</a></td><td>%s</td><td>%s</td><td>%s</td></tr>" %
            (run["id"], run["id"], escape(run["started_at"]), escape(run["status"]),
             escape(", ".join(json.loads(run["config_json"])["providers"]))) for run in runs)
        body = ("<h2>Saved experiments</h2><div class='card'><p>Select a provider and one or two problems. "
                "Each problem uses up to 8 calls per provider. API keys stay on this computer.</p>"
                "<label>Provider <select id='provider'><option value='groq'>Groq</option>"
                "<option value='gemini'>Gemini</option><option value='both'>Both</option></select></label> "
                "<label>Problems <select id='problems'><option value='1'>1</option>"
                "<option value='2'>2</option></select></label> "
                "<button id='start' onclick='startPilot()' style='padding:10px 16px;border:0;"
                "border-radius:8px;background:#17634f;color:white;cursor:pointer'>Start live pilot</button>"
                "<span id='start-status' style='margin-left:12px'></span>"
                "<script>async function startPilot(){let s=document.getElementById('start-status');"
                "s.textContent='Starting…';try{let r=await fetch('/api/start',{method:'POST',"
                "headers:{'Content-Type':'application/json'},body:JSON.stringify({"
                "provider:document.getElementById('provider').value,"
                "problems:Number(document.getElementById('problems').value)})});"
                "let d=await r.json();s.textContent=r.ok?d.message:(d.detail||'Could not start');"
                "if(r.ok)setTimeout(()=>location.reload(),3000)}catch(e){s.textContent=String(e)}}"
                "</script></div><h2>Runs</h2><div class='card'>")
        body += ("<table><thead><tr><th>Run</th><th>Started UTC</th><th>Status</th><th>Providers</th>"
                 "</tr></thead><tbody>" + rows + "</tbody></table>"
                 "<p class='muted'>Partial means an API request failed. Open the run to see its error and completed trials.</p>"
                 if rows else
                 "<p>No runs yet. Add the two keys to <code>.env</code>, then start the pilot above "
                 "or run <code>python3 -m breakingpoint run</code>.</p>")
        return layout("BreakingPoint runs", body + "</div>")

    @app.get("/api/runs/{run_id}")
    def api_run(run_id: int):
        try:
            run = load_report(db_path, run_id)
        except KeyError:
            raise HTTPException(404, "Run not found")
        return {"summary": summarize(run), "run": run}

    @app.get("/runs/{run_id}", response_class=HTMLResponse)
    def run_page(run_id: int) -> str:
        try:
            run = load_report(db_path, run_id)
        except KeyError:
            raise HTTPException(404, "Run not found")
        summary = summarize(run)
        body = ("<p><a href='/'>← All runs</a></p><h2>Run %d <small>· %s</small></h2>" %
                (run_id, escape(run["status"])))
        errors = [trial for trial in run["trials"] if trial["error"]]
        if errors:
            body += "<div class='card' style='border-color:#e9c5b8;background:#fff8f5'><b>API issues interrupted this run</b><ul>"
            for trial in errors:
                body += "<li>%s · %s: %s</li>" % (escape(trial["provider"]),
                                                   escape(trial["variant"]), escape(trial["error"]))
            body += "</ul><p>Completed trial results remain available below.</p></div>"
        body += "<p class='muted'>Candidates are direct-pass / multi-turn constraint-failure pairs. One observation is not a reproducible finding.</p>"
        cards = []
        for provider, stats in summary["providers"].items():
            cards.append("<div class='metric'><strong>%d</strong><span>%s candidate breaks</span></div>" %
                         (stats["candidate_breaks"], escape(provider)))
            cards.append("<div class='metric'><strong>%d</strong><span>%s API calls</span></div>" %
                         (stats["calls"], escape(provider)))
        body += "<div class='grid'>" + "".join(cards) + "</div>"
        rows = []
        for trial in run["trials"]:
            candidate = trial["id"] in summary["candidate_trial_ids"]
            rows.append("<tr><td><a href='#trial-%d'>#%d</a></td><td>%s</td><td>%d</td><td>%s</td><td>%s</td><td>%d</td><td>%s</td></tr>" %
                        (trial["id"], trial["id"], escape(trial["provider"]), trial["seed"],
                         escape(trial["variant"]), pill(trial["outcome"]), trial["calls"],
                         "Candidate" if candidate else ""))
        body += "<h2>All trials</h2><div class='card'><table><thead><tr><th>ID</th><th>Provider</th><th>Seed</th><th>Path</th><th>Outcome</th><th>Calls</th><th>Pair</th></tr></thead><tbody>" + "".join(rows) + "</tbody></table></div>"
        body += "<h2>Failure evidence and transcripts</h2>"
        for trial in run["trials"]:
            content = ("<p><b>Model:</b> %s · <b>Seed:</b> %d · <b>Repeat:</b> %d · <b>Tokens:</b> %d in / %d out</p>" %
                       (escape(trial["model"]), trial["seed"], trial["repeat_index"],
                        trial["input_tokens"], trial["output_tokens"]))
            if trial["violations"]:
                content += "<p><b>Violations:</b> %s</p>" % escape("; ".join(trial["violations"]))
            if trial["error"]:
                content += "<p><b>API error:</b> %s</p>" % escape(trial["error"])
            content += "<p><b>Reference schedule:</b></p><pre>%s</pre>" % escape(json.dumps(trial["reference"], indent=2))
            content += "<p><b>Final constraints:</b></p><pre>%s</pre>" % escape(json.dumps(trial["final_state"], indent=2))
            for message in trial["messages"]:
                content += ("<div class='turn %s'><b>%s</b><pre>%s</pre></div>" %
                            (escape(message["role"]), escape(message["role"].title()),
                             escape(message["content"])))
            body += ("<details id='trial-%d'><summary>#%d · %s · %s · %s</summary><div>%s</div></details>" %
                     (trial["id"], trial["id"], escape(trial["provider"]),
                      escape(trial["variant"]), pill(trial["outcome"]), content))
        return layout("BreakingPoint run %d" % run_id, body)

    return app
