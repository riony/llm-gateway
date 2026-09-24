#!/usr/bin/env bash
# drill_split_brain.sh — Phase 2 gate: two gateways racing for the same submit
# lease must produce EXACTLY ONE winner, every round. Runs the real lease CAS
# from BOTH hosts (this workstation + GATEWAY_HOST) against the production primary on a
# synthetic served name, so nothing is qsub'd. Pass = exactly 1 WIN per round.
#   scripts/chaos/drill_split_brain.sh [rounds=20]
set -uo pipefail
ROUNDS=${1:-20}; SERVED="drill-split-brain"
REPO=$(cd "$(dirname "$0")/../.." && pwd); mkdir -p "$REPO/docs/chaos"
exec > >(tee "$REPO/docs/chaos/split-brain-$(date +%Y%m%d-%H%M%S).log") 2>&1
export PGPASSWORD="$(cat "$HOME/.config/llm-gateway/pg-llmgw.pw")"
PY_LOCAL="$REPO/gateway/.venv/bin/python"; LOCAL_DSN="postgresql://llmgw@GATEWAY_IP:5432/llmgw"
ACQ='import asyncio,sys
from llm_gateway.db import leases as L
dsn,served,owner=sys.argv[1:4]
ok,_=asyncio.run(L.acquire(dsn,served,owner,30)); print("WIN" if ok else "lose")'
REL='import asyncio,sys
from llm_gateway.db import leases as L
dsn,served,owner=sys.argv[1:4]; asyncio.run(L.release(dsn,served,owner))'
local_py()  { (cd "$REPO/gateway" && timeout 45 "$PY_LOCAL" -c "$1" "$LOCAL_DSN" "$SERVED" "$2" </dev/null); }
remote_py() { timeout 45 ssh -n -o BatchMode=yes GATEWAY_HOST 'cd <gateway-checkout>/gateway && PGPASSWORD="$(cat ~/.config/llm-gateway/pg-llmgw.pw)" .venv/bin/python -c "$1" postgresql://llmgw@127.0.0.1:5432/llmgw '"$SERVED"' '"$2"; }
# remote needs the code as an argument: pass via a here-string-safe base64
ACQ64=$(printf %s "$ACQ" | base64 -w0); REL64=$(printf %s "$REL" | base64 -w0)
remote_run() { timeout 45 ssh -n -o BatchMode=yes GATEWAY_HOST 'cd <gateway-checkout>/gateway && PGPASSWORD="$(cat ~/.config/llm-gateway/pg-llmgw.pw)" .venv/bin/python -c "$(echo '"$1"' | base64 -d)" postgresql://llmgw@127.0.0.1:5432/llmgw '"$SERVED"' '"$2"; }
T=$(mktemp -d); fail=0; wl=0; wr=0
# Measure the remote path's latency once (ssh + interpreter start), so the local
# jitter is scaled to it: 0..2x RTT means either side can arrive first.
t0=$(date +%s.%N); remote_run "$REL64" GATEWAY_HOST.drill >/dev/null 2>&1; rtt=$(awk -v a="$t0" -v b="$(date +%s.%N)" 'BEGIN{print b-a}')
echo "remote round-trip: ${rtt}s (local jitter 0..2x that)"
for r in $(seq 1 "$ROUNDS"); do
  local_py "$REL" STANDBY_HOST.drill >/dev/null 2>&1; remote_run "$REL64" GATEWAY_HOST.drill >/dev/null 2>&1
  # Fair race: the remote side pays an ssh round-trip (~50-150 ms) before its
  # acquire; delay the local side by a random 0-400 ms so either can arrive first.
  ( sleep "$(awk -v r="$rtt" -v x="$RANDOM" 'BEGIN{printf "%.3f", r*2*x/32767}')"; local_py "$ACQ" STANDBY_HOST.drill ) > "$T/a" 2>/dev/null & pa=$!
  remote_run "$ACQ64" GATEWAY_HOST.drill > "$T/b" 2>/dev/null & pb=$!
  wait "$pa" "$pb"      # explicit PIDs: bash >= 5.1 makes a bare `wait` also wait for the
                        # `exec > >(tee …)` process substitution, which never exits -> hang
  a=$(cat "$T/a"); b=$(cat "$T/b"); wins=$(printf "%s\n%s\n" "$a" "$b" | grep -c WIN)
  printf "round %2d: STANDBY_HOST=%-4s GATEWAY_HOST=%-4s wins=%s\n" "$r" "$a" "$b" "$wins"
  [ "$wins" = 1 ] || { fail=1; echo "  FAIL: expected exactly 1 winner"; }
  [ "$a" = WIN ] && wl=$((wl+1)); [ "$b" = WIN ] && wr=$((wr+1))
done
echo "winners: STANDBY_HOST=$wl GATEWAY_HOST=$wr"
[ "$wl" -gt 0 ] && [ "$wr" -gt 0 ] || { fail=1; echo "  FAIL: one side never won — the race was not contested in both orders"; }
local_py "$REL" STANDBY_HOST.drill >/dev/null 2>&1; remote_run "$REL64" GATEWAY_HOST.drill >/dev/null 2>&1; rm -rf "$T"
[ $fail = 0 ] && echo "DRILL PASS $(date -Iseconds): exactly one winner in every one of $ROUNDS contested rounds" || { echo "DRILL FAIL $(date -Iseconds)"; exit 1; }
