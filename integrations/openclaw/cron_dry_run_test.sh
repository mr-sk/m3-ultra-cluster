#!/bin/bash
# Offline checks for cron_dry_run.sh, against a fake openclaw CLI that records its calls and
# applies --no-deliver / --announce edits to a temporary jobs.json.
# usage: integrations/openclaw/cron_dry_run_test.sh
HERE=$(cd "$(dirname "$0")" && pwd)
T=$(mktemp -d)
trap 'rm -rf "$T"' EXIT
pass=0; fail=0
check() { if eval "$2"; then pass=$((pass+1)); echo "ok   $1"; else fail=$((fail+1)); echo "FAIL $1"; fi; }

cat > "$T/fake_openclaw.py" <<'EOF'
import json, os, sys, time
d = os.environ["OPENCLAW_DIR"]
open(os.path.join(d, "calls.log"), "a").write(" ".join(sys.argv[1:]) + "\n")
path = os.path.join(d, "cron/jobs.json")
data = json.load(open(path))
args = sys.argv[1:]
if args[:2] == ["cron", "edit"]:
    job = next(j for j in data["jobs"] if j["id"] == args[2])
    dv = job["delivery"]
    if "--no-deliver" in args:
        dv["mode"] = "none"
    if "--announce" in args:
        dv["mode"] = "announce"
    for flag, key in (("--channel", "channel"), ("--to", "to"), ("--account", "accountId")):
        if flag in args:
            dv[key] = args[args.index(flag) + 1]
    if "--best-effort-deliver" in args:
        dv["bestEffort"] = True
    if "--no-best-effort-deliver" in args:
        dv["bestEffort"] = False
    json.dump(data, open(path, "w"))
elif args[:2] == ["cron", "run"]:
    if os.environ.get("FAKE_RUN_FAIL"):
        sys.exit(1)
    rec = {"ts": int(time.time() * 1000), "jobId": args[2], "action": "finished", "status": "ok",
           "provider": "dscluster", "model": "deepseek-v4-flash", "durationMs": 1234,
           "usage": {"total_tokens": 99}, "summary": "FAKE SUMMARY"}
    os.makedirs(os.path.join(d, "cron/runs"), exist_ok=True)
    open(os.path.join(d, "cron/runs", args[2] + ".jsonl"), "a").write(json.dumps(rec) + "\n")
    print('{"ok": true, "enqueued": true}')
EOF

ORIG='{"mode": "announce", "channel": "discord", "to": "channel:42", "accountId": "lil-sis", "bestEffort": true}'
setup() {
  rm -rf "$T/oc"; mkdir -p "$T/oc/cron/runs"
  cat > "$T/oc/cron/jobs.json" <<EOF
{"version": 1, "jobs": [
 {"id": "j1", "name": "mining-report", "agentId": "qwen-local", "payload": {"timeoutSeconds": 5}, "delivery": $ORIG},
 {"id": "j2", "name": "bookshelf-heartbeat", "agentId": "bookshelf", "payload": {}, "delivery": $ORIG}]}
EOF
}
delivery() { python3 -c "import json,sys; print(json.dumps(next(j for j in json.load(open('$T/oc/cron/jobs.json'))['jobs'] if j['name']==sys.argv[1])['delivery'], sort_keys=True))" "$1"; }
WANT=$(python3 -c "import json,sys; print(json.dumps(json.loads(sys.argv[1]), sort_keys=True))" "$ORIG")
run() { OPENCLAW_DIR="$T/oc" OPENCLAW_CMD="python3 $T/fake_openclaw.py" DRY_RUN_POLL=0.1 "$HERE/cron_dry_run.sh" "$@" > "$T/out" 2>&1; echo $? > "$T/rc"; }

setup; FAKE_RUN_FAIL=1 run mining-report
check "restores delivery when the run fails" \
  '[ "$(delivery mining-report)" = "$WANT" ] && tail -1 "$T/oc/calls.log" | grep -q "cron edit j1 --announce" && [ "$(cat $T/rc)" != 0 ]'
check "delivery was off during the failed run" 'grep -q "cron edit j1 --no-deliver" "$T/oc/calls.log"'

setup; run mining-report
check "restores delivery on success" \
  '[ "$(delivery mining-report)" = "$WANT" ] && [ "$(cat $T/rc)" = 0 ] && grep -q "status ok" "$T/out" && grep -q "FAKE SUMMARY" "$T/out"'
check "run happened between the two edits" \
  '[ "$(cut -d" " -f2 "$T/oc/calls.log" | tr "\n" " ")" = "edit run edit " ]'

setup; run bookshelf-heartbeat
check "refuses a job that isn't qwen-local" \
  '[ "$(cat $T/rc)" = 2 ] && ! grep -q edit "$T/oc/calls.log" 2>/dev/null'

setup; run no-such-job
check "unknown job exits 2 without edits" '[ "$(cat $T/rc)" = 2 ] && [ ! -f "$T/oc/calls.log" ]'

echo "$pass/$((pass+fail)) passed"
[ $fail = 0 ]
