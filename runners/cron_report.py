"""Per-job summary of openclaw cron runs, for session_report.py's "Cron jobs" section.

fetch_records(head, since_ms) reads ~/.openclaw/cron/runs/*.jsonl on the head node over one ssh
call, keeping only finished runs in the window and only these fields (never the run's summary
text): ts, jobId, status, durationMs, provider, model, delivered, total_tokens. It also returns
the job id -> name map from ~/.openclaw/cron/jobs.json.
"""
import json, statistics, subprocess

REMOTE = r'''
import glob, json, os, sys
since = int(sys.argv[1]); out = []
for f in glob.glob(os.path.expanduser("~/.openclaw/cron/runs/*.jsonl")):
    for line in open(f):
        try:
            r = json.loads(line)
        except ValueError:
            continue
        if r.get("action") != "finished" or (r.get("ts") or 0) < since:
            continue
        u = r.get("usage") or {}
        out.append({k: r.get(k) for k in ("ts", "jobId", "status", "durationMs", "provider", "model", "delivered")})
        out[-1]["total_tokens"] = u.get("total_tokens", u.get("totalTokens"))
try:
    jobs = {j["id"]: j.get("name") for j in json.load(open(os.path.expanduser("~/.openclaw/cron/jobs.json")))["jobs"]}
except Exception:
    jobs = {}
print(json.dumps({"records": out, "jobs": jobs}))
'''


def fetch_records(head, since_ms):
    r = subprocess.run(["ssh", "-o", "BatchMode=yes", head, "/usr/bin/python3 - %d" % since_ms],
                       input=REMOTE, capture_output=True, text=True)
    try:
        d = json.loads(r.stdout)
        return d["records"], d["jobs"]
    except ValueError:
        return None, {}


def cron_summary(records, jobs):
    if not records:
        return ["(no cron runs in this window)"]
    by_job = {}
    for r in sorted(records, key=lambda r: r.get("ts") or 0):
        by_job.setdefault(jobs.get(r.get("jobId"), r.get("jobId")), []).append(r)
    lines = []
    for name in sorted(by_job, key=str):
        rs = by_job[name]
        st = [r.get("status") for r in rs]
        secs = [r["durationMs"] / 1000 for r in rs if r.get("durationMs") is not None and r.get("status") != "skipped"]
        provs = []
        for r in rs:
            if r.get("provider") and (not provs or provs[-1] != r["provider"]):
                provs.append(r["provider"])
        lines.append("%s: %d runs (ok %d, error %d, skipped %d), median %s, max %s, delivered %d/%d, provider %s" % (
            name, len(rs), st.count("ok"), st.count("error"), st.count("skipped"),
            "%.0fs" % statistics.median(secs) if secs else "-", "%.0fs" % max(secs) if secs else "-",
            sum(1 for r in rs if r.get("delivered")), len(rs), "→".join(provs) or "-"))
    return lines
