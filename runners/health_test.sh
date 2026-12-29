#!/bin/bash
# Offline checks for health.sh: a fake ssh stands in for the nodes, the server URL is a closed
# port, DRY_RUN keeps it from restarting anything or showing notifications.
# usage: runners/health_test.sh
cd "$(dirname "$0")"; T=$(mktemp -d); trap 'rm -rf "$T"' EXIT
cat > "$T/ssh" <<'S'
#!/bin/bash
case $(cat "$FAKE_STATE") in
  unreachable) exit 255;;
  down*) for h in purplestudio orangestudio; do echo "host=$h wired=86016 rdma=2 rdma_want=2 tbip=192.168.0.1 server=0 bench=0 free=40"; done; echo tracebacks=0;;
esac
case $(cat "$FAKE_STATE") in  # extra lines: down+cron (a job keeps skipping), down+dsmlN / down+loopsN (server log counts)
  *+cron) echo "cron_bad=mining-report:skipped×3 cron_total=7";;
  *+dsml*) echo "dsml_fail=$(sed 's/.*+dsml//' "$FAKE_STATE")"; echo loops=0;;
  *+loops*) echo dsml_fail=0; echo "loops=$(sed 's/.*+loops//' "$FAKE_STATE")";;
  down*) echo "cron_bad= cron_total=7";;
esac
S
chmod +x "$T/ssh"
printf 'HEAD=fakehead\nPEER=fakepeer\nSERVER_URL=http://127.0.0.1:9\n' > "$T/env"
bad=0
run() {  # run NAME STATE... : one health check per STATE, fresh state dir and log
  local name=$1; shift; rm -rf "$T/state" "$T/log"
  for st in "$@"; do echo "$st" > "$T/fake"
    CLUSTER_ENV="$T/env" FAKE_STATE="$T/fake" HEALTH_SSH="$T/ssh" HEALTH_LOG="$T/log" STATE_DIR="$T/state" \
      DRY_RUN=1 PROXY_PORT=${PROXY_PORT:-8091} bash ./health.sh; done; }
n=0
check() { n=$((n+1)); if eval "$2"; then echo "ok   $1"; else echo "FAIL $1"; sed 's/^/     /' "$T/log"; bad=$((bad+1)); fi; }

run wifi unreachable unreachable unreachable down
check "network drops between this Mac and purple don't count toward a restart" '! grep -q restarting "$T/log"'
run outage down down down
check "a server that is down 3 checks in a row while purple answers is restarted" 'grep -q "restarting the server" "$T/log"'
run blip down
check "a single failed check is logged but not notified" 'grep -q "server not answering" "$T/log" && ! grep -q "would notify" "$T/log"'
run lasting down unreachable
check "a problem lasting 2 checks is notified once" '[ "$(grep -c "would notify: problem" "$T/log")" = 1 ]'
run cronskip down+cron down+cron
check "a cron job that keeps skipping is notified once, by name" \
  '[ "$(grep -c "would notify: problem" "$T/log")" = 1 ] && grep "would notify: problem" "$T/log" | grep -q "mining-report"'
run cronquiet down+cron
check "a skipping cron job is logged at once but not notified on one check" 'grep -q "mining-report" "$T/log" && ! grep -q "would notify" "$T/log"'
run dsml down+dsml0 down+dsml3
check "a new tool-call parse failure is notified at once" 'grep -q "would notify: tool call returned as text" "$T/log"'
run dsmlsame down+dsml3 down+dsml3
check "old parse failures already in the log stay quiet" '! grep -q "tool call returned as text" "$T/log"'
run loops down+loops1 down+loops2
check "a new loop stop is notified" 'grep -q "would notify: loop stopped" "$T/log"'
echo "$((n - bad))/$n passed"; exit $bad
