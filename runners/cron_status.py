"""One line for the health watch about openclaw's cron jobs (runs on purple as ~/m3_cron_status.py).

  cron_bad=<name:skipped×N,name:error×N,name:delivery or empty> cron_total=<enabled jobs>

An enabled job is bad when it skipped 2+ times in a row (e.g. its model server is down: a skip
looks just like a quiet night otherwise), errored at its last run, or failed to deliver while it
announces. Reads only names, ids, enabled, delivery mode and the state counters: never prompts,
outputs or error text. Never fails: an unreadable file prints cron_bad=state-unreadable.
usage: python3 cron_status.py [--jobs ~/.openclaw/cron/jobs.json] [--state ~/.openclaw/cron/jobs-state.json]
"""
import argparse, json, os


def bad_jobs(jobs, states):
    bad, total = [], 0
    for j in jobs:
        if not j.get("enabled", True):
            continue
        total += 1
        s = (states.get(j.get("id")) or {}).get("state") or {}
        name = j.get("name") or j.get("id")
        if (s.get("consecutiveSkipped") or 0) >= 2:
            bad.append("%s:skipped×%d" % (name, s["consecutiveSkipped"]))
        if (s.get("consecutiveErrors") or 0) >= 1:
            bad.append("%s:error×%d" % (name, s["consecutiveErrors"]))
        if s.get("lastDeliveryStatus") == "failed" and (j.get("delivery") or {}).get("mode") == "announce":
            bad.append("%s:delivery" % name)
    return bad, total


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--jobs", default=os.path.expanduser("~/.openclaw/cron/jobs.json"))
    ap.add_argument("--state", default=os.path.expanduser("~/.openclaw/cron/jobs-state.json"))
    a = ap.parse_args()
    try:
        with open(a.jobs) as f:
            jobs = json.load(f)["jobs"]
        with open(a.state) as f:
            states = json.load(f)["jobs"]
        bad, total = bad_jobs(jobs, states)
    except Exception:
        bad, total = ["state-unreadable"], 0
    print("cron_bad=%s cron_total=%d" % (",".join(bad), total))


if __name__ == "__main__":
    main()
