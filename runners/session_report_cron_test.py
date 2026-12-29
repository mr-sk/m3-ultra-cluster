"""Offline checks for cron_report.cron_summary (the session report's "Cron jobs" section).
usage: python3 runners/session_report_cron_test.py
"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from cron_report import cron_summary

JOBS = {"j1": "mining-report", "j2": "water-usage-daily"}


def rec(ts, status, ms, provider="dscluster", delivered=True, job="j1"):
    return {"ts": ts, "jobId": job, "status": status, "durationMs": ms, "provider": provider,
            "model": "deepseek-v4-flash", "delivered": delivered, "total_tokens": 100}


def test_counts_and_medians():
    out = cron_summary([rec(1, "ok", 10000), rec(2, "error", 30000, delivered=False), rec(3, "ok", 12000)], JOBS)
    assert out == ["mining-report: 3 runs (ok 2, error 1, skipped 0), median 12s, max 30s, delivered 2/3, "
                   "provider dscluster"], out


def test_provider_change_shown():
    out = cron_summary([rec(2, "ok", 5000), rec(1, "ok", 5000, provider="anthropic")], JOBS)
    assert out[0].endswith("provider anthropic→dscluster"), out


def test_no_records():
    assert cron_summary([], JOBS) == ["(no cron runs in this window)"]


def test_skipped_runs_without_duration_and_one_line_per_job():
    out = cron_summary([rec(1, "skipped", None, provider=None, delivered=False, job="j2"), rec(2, "ok", 4000)], JOBS)
    assert out == ["mining-report: 1 runs (ok 1, error 0, skipped 0), median 4s, max 4s, delivered 1/1, provider dscluster",
                   "water-usage-daily: 1 runs (ok 0, error 0, skipped 1), median -, max -, delivered 0/1, provider -"], out


def test_skipped_runs_left_out_of_durations():
    out = cron_summary([rec(1, "skipped", 900), rec(2, "skipped", 900), rec(3, "ok", 32000)], JOBS)
    assert "median 32s, max 32s" in out[0], out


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
