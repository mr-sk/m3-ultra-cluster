"""Offline checks for cron_status.py (the health watch's view of openclaw's cron jobs).
usage: python3 runners/cron_status_test.py
"""
import json, os, subprocess, sys, tempfile

SCRIPT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "cron_status.py")
PROMPT = "SECRET PROMPT TEXT run the report"


def job(jid, name, enabled=True, mode="announce"):
    return {"id": jid, "name": name, "agentId": "qwen-local", "enabled": enabled,
            "payload": {"kind": "agentTurn", "message": PROMPT}, "delivery": {"mode": mode, "channel": "discord"}}


def run(jobs, state, write_state=True):
    d = tempfile.mkdtemp()
    jp, sp = os.path.join(d, "jobs.json"), os.path.join(d, "jobs-state.json")
    json.dump({"version": 1, "jobs": jobs}, open(jp, "w"))
    if write_state:
        json.dump({"version": 1, "jobs": {k: {"state": v} for k, v in state.items()}}, open(sp, "w"))
    r = subprocess.run([sys.executable, SCRIPT, "--jobs", jp, "--state", sp], capture_output=True, text=True)
    return r.returncode, r.stdout.strip()


def test_skipping_job_reported():
    rc, out = run([job("a", "mining-report")], {"a": {"lastStatus": "skipped", "consecutiveSkipped": 3}})
    assert rc == 0 and out == "cron_bad=mining-report:skipped×3 cron_total=1", out


def test_single_skip_reported():
    # most jobs fire once a day and skipped runs aren't queued: one skip is a lost report
    # (the watch's 2-check rule still filters blips: the state stays put until the next fire)
    rc, out = run([job("a", "mining-report")], {"a": {"lastStatus": "skipped", "consecutiveSkipped": 1}})
    assert out == "cron_bad=mining-report:skipped×1 cron_total=1", out


def test_healthy_job_is_quiet():
    rc, out = run([job("a", "mining-report")], {"a": {"lastStatus": "ok", "consecutiveSkipped": 0}})
    assert out == "cron_bad= cron_total=1", out


def test_disabled_job_ignored():
    rc, out = run([job("a", "old", enabled=False), job("b", "ok-job")],
                  {"a": {"consecutiveErrors": 67}, "b": {"lastStatus": "ok"}})
    assert out == "cron_bad= cron_total=1", out


def test_error_and_delivery_reported():
    rc, out = run([job("a", "water"), job("b", "reddit"), job("c", "electricity", mode="none")],
                  {"a": {"consecutiveErrors": 2}, "b": {"lastDeliveryStatus": "failed"},
                   "c": {"lastDeliveryStatus": "failed"}})
    assert out == "cron_bad=water:error×2,reddit:delivery cron_total=3", out


def test_missing_state_file():
    rc, out = run([job("a", "x")], {}, write_state=False)
    assert rc == 0 and out == "cron_bad=state-unreadable cron_total=0", (rc, out)


def test_output_has_no_prompt_text():
    rc, out = run([job("a", "mining-report")], {"a": {"consecutiveSkipped": 5, "lastError": PROMPT}})
    assert PROMPT not in out and "SECRET" not in out, out


if __name__ == "__main__":
    tests = [(n, f) for n, f in sorted(globals().items()) if n.startswith("test_")]
    failed = 0
    for n, f in tests:
        try:
            f(); print("ok  ", n)
        except Exception as e:
            failed += 1; print("FAIL", n, type(e).__name__, e)
    print("%d/%d passed" % (len(tests) - failed, len(tests)))
    sys.exit(1 if failed else 0)
