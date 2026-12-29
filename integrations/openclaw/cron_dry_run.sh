#!/bin/bash
# Run one lil-sis (qwen-local) openclaw cron job now, with its Discord delivery switched off,
# print the result for review, and always switch delivery back (also on failure or Ctrl-C).
# Runs on purple. usage: cron_dry_run.sh JOB_NAME
# Exit: 0 run ok, 1 run failed or no record, 2 unknown or non-qwen-local job,
#       3 delivery could not be restored (check `cron list` by hand).
# Overrides (for the test): OPENCLAW_DIR (~/.openclaw), OPENCLAW_CMD (node + openclaw CLI),
# DRY_RUN_POLL (seconds between checks for the run record, default 5).
NAME=$1
[ -n "$NAME" ] || { echo "usage: $0 JOB_NAME"; exit 2; }
OPENCLAW_DIR=${OPENCLAW_DIR:-$HOME/.openclaw}
OPENCLAW_CMD=${OPENCLAW_CMD:-/opt/homebrew/Cellar/node@22/22.22.0/bin/node $HOME/Work/openclaw/dist/index.js}
POLL=${DRY_RUN_POLL:-5}
JOBS=$OPENCLAW_DIR/cron/jobs.json
PY=$(command -v python3)

# id agent mode channel to account besteffort timeout, tab-separated ("-" for missing)
info=$("$PY" - "$JOBS" "$NAME" <<'EOF'
import json, sys
jobs = [j for j in json.load(open(sys.argv[1]))["jobs"] if j.get("name") == sys.argv[2]]
if len(jobs) != 1:
    sys.exit(1)
j = jobs[0]; d = j.get("delivery") or {}
print("\t".join(str(x) if x not in (None, "") else "-" for x in (
    j["id"], j.get("agentId"), d.get("mode", "none"), d.get("channel"), d.get("to"),
    d.get("accountId"), d.get("bestEffort", False), (j.get("payload") or {}).get("timeoutSeconds") or 600)))
EOF
) || { echo "no single job named $NAME in $JOBS"; exit 2; }
IFS=$'\t' read -r ID AGENT MODE CHANNEL TO ACCOUNT BEST TIMEOUT <<< "$info"
[ "$AGENT" = qwen-local ] || { echo "$NAME belongs to agent $AGENT, not qwen-local: refusing"; exit 2; }

delivery_json() { "$PY" -c "import json,sys; print(json.dumps(next(j for j in json.load(open(sys.argv[1]))['jobs'] if j['id']==sys.argv[2]).get('delivery'), sort_keys=True))" "$JOBS" "$ID"; }
SAVED=$(delivery_json)

restore() {
  [ "$MODE" = announce ] || return 0
  local args=(--announce)
  [ "$CHANNEL" != - ] && args+=(--channel "$CHANNEL")
  [ "$TO" != - ] && args+=(--to "$TO")
  [ "$ACCOUNT" != - ] && args+=(--account "$ACCOUNT")
  if [ "$BEST" = True ]; then args+=(--best-effort-deliver); else args+=(--no-best-effort-deliver); fi
  $OPENCLAW_CMD cron edit "$ID" "${args[@]}" > /dev/null
  if [ "$(delivery_json)" = "$SAVED" ]; then
    echo "delivery restored: $MODE -> $CHANNEL $TO"
  else
    echo "WARNING: delivery NOT restored for $NAME. Was: $SAVED  Now: $(delivery_json)"
    RC=3
  fi
}
RC=1
trap 'restore; exit $RC' EXIT
trap 'exit' INT TERM

if [ "$MODE" = announce ]; then
  $OPENCLAW_CMD cron edit "$ID" --no-deliver > /dev/null || { echo "could not switch delivery off"; exit; }
  echo "delivery off for $NAME"
fi

RUNS=$OPENCLAW_DIR/cron/runs/$ID.jsonl
before=$(wc -l < "$RUNS" 2>/dev/null || echo 0)
echo "running $NAME ($ID), timeout ${TIMEOUT}s"
$OPENCLAW_CMD cron run "$ID" --expect-final --timeout $(( (TIMEOUT + 60) * 1000 )) > /dev/null \
  || { echo "cron run failed to start"; exit; }

deadline=$(( $(date +%s) + TIMEOUT + 60 ))
while [ "$(date +%s)" -lt $deadline ]; do
  rec=$(tail -n +$((before + 1)) "$RUNS" 2>/dev/null | grep '"finished"' | tail -1)
  [ -n "$rec" ] && break
  sleep "$POLL"
done
[ -n "$rec" ] || { echo "no finished run record after ${TIMEOUT}s"; exit; }

status=$("$PY" -c '
import json, sys
r = json.loads(sys.argv[1]); u = r.get("usage") or {}
print("status", r.get("status"), "| provider", r.get("provider"), "| model", r.get("model"),
      "| %.0fs" % ((r.get("durationMs") or 0) / 1000), "| tokens", u.get("total_tokens", u.get("totalTokens", "?")))
print("----- summary -----"); print(r.get("summary") or r.get("error") or "(none)")
' "$rec")
echo "$status"
case "$status" in "status ok "*) RC=0 ;; esac
