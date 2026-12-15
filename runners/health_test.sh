#!/bin/bash
# Offline checks for health.sh: a fake ssh stands in for the nodes, the server URL is a closed
# port, DRY_RUN keeps it from restarting anything or showing notifications.
# usage: runners/health_test.sh
cd "$(dirname "$0")"; T=$(mktemp -d); trap 'rm -rf "$T"' EXIT
cat > "$T/ssh" <<'S'
#!/bin/bash
case $(cat "$FAKE_STATE") in
  unreachable) exit 255;;
  down) for h in purplestudio orangestudio; do echo "host=$h wired=86016 rdma=2 rdma_want=2 tbip=192.168.0.1 server=0 bench=0 free=40"; done; echo tracebacks=0;;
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
check() { if eval "$2"; then echo "ok   $1"; else echo "FAIL $1"; sed 's/^/     /' "$T/log"; bad=$((bad+1)); fi; }

run wifi unreachable unreachable unreachable down
check "network drops between this Mac and purple don't count toward a restart" '! grep -q restarting "$T/log"'
run outage down down down
check "a server that is down 3 checks in a row while purple answers is restarted" 'grep -q "restarting the server" "$T/log"'
run blip down
check "a single failed check is logged but not notified" 'grep -q "server not answering" "$T/log" && ! grep -q "would notify" "$T/log"'
run lasting down unreachable
check "a problem lasting 2 checks is notified once" '[ "$(grep -c "would notify: problem" "$T/log")" = 1 ]'
echo "$((4 - bad))/4 passed"; exit $bad
