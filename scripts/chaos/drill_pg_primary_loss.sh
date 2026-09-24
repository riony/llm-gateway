#!/usr/bin/env bash
# drill_pg_primary_loss.sh — chaos drill: lose the Postgres primary while a
# gateway is mirroring to it. Pass criteria (plan §13.3 + §12a invariants):
#   1. the gateway KEEPS SERVING (/v1/models 200) with the DB down
#   2. /health reports postgres connected=false with errors>0 — "unreachable",
#      never mistaken for "empty"; nothing is dropped while the queue has room
#   3. after the primary returns: writer reconnects, queue drains, written rises
#   4. the replica resumes streaming (checked from the primary)
# Targets the PASSIVE standby gateway by default (no user traffic). Run against
# production only inside a D7 window.
#   scripts/chaos/drill_pg_primary_loss.sh [gateway_health_url] [bearer_token_file]
set -uo pipefail
GW=${1:-https://127.0.0.1:8443}; TOK=$(cat "${2:-$HOME/.config/llm-gateway/client_token}" 2>/dev/null || true)
# Evidence: every run writes its own timestamped log (never overwrite — the FAILED
# first run on 2026-09-06 was lost because both runs used a date-only name).
REPO=$(cd "$(dirname "$0")/../.." && pwd); mkdir -p "$REPO/docs/chaos"
exec > >(tee "$REPO/docs/chaos/pg-primary-loss-$(date +%Y%m%d-%H%M%S).log") 2>&1
H() { curl -sk --no-alpn -m 5 "$GW/health"; }
PG() { python3 -c "import sys,json;d=json.load(sys.stdin)['postgres'];print(d['connected'],d['queued'],d['written'],d['dropped'],d['errors'])"; }
PRIM='ssh -o BatchMode=yes GATEWAY_HOST'
echo "== baseline =="; read c q w d e < <(H | PG); echo "connected=$c queued=$q written=$w dropped=$d errors=$e"; [ "$c" = True ] || { echo "FAIL: not connected at baseline"; exit 1; }
echo "== INJECT: stop the primary =="; $PRIM 'systemctl --user stop llmgw-postgres'; sleep 25   # > writer ping interval (15 s)
code=$(curl -sk --no-alpn -m 5 -o /dev/null -w '%{http_code}' -H "Authorization: Bearer $TOK" "$GW/v1/models")
read c2 q2 w2 d2 e2 < <(H | PG); echo "during outage: /v1/models=$code connected=$c2 queued=$q2 written=$w2 dropped=$d2 errors=$e2"
ok=1
[ "$code" = 200 ] || { echo "FAIL(1): gateway stopped serving"; ok=0; }
[ "$c2" = False ] && [ "$e2" -gt "$e" ] || { echo "FAIL(2): outage not reported as unreachable"; ok=0; }
[ "$d2" -eq "$d" ] || { echo "FAIL(2): writes dropped while queue had room"; ok=0; }
echo "== RECOVER: start the primary =="; $PRIM 'systemctl --user start llmgw-postgres'; sleep 20
read c3 q3 w3 d3 e3 < <(H | PG); echo "after recovery: connected=$c3 queued=$q3 written=$w3 dropped=$d3 errors=$e3"
[ "$c3" = True ] && [ "$w3" -ge "$w2" ] && [ "$q3" -le 1 ] || { echo "FAIL(3): writer did not reconnect/drain"; ok=0; }
repl=$($PRIM 'export PATH=$HOME/apptainer/bin:$PATH; apptainer exec --cleanenv --env PGPASSWORD="$(cat ~/.config/llm-gateway/pg-superuser.pw)" -B ~/pgdata:/var/lib/postgresql/data -B ~/pgrun:/run/postgresql <gateway-checkout>/containers/postgres-16.sif psql -h /run/postgresql -U postgres -tAc "select state from pg_stat_replication"' 2>/dev/null)
echo "replica state from primary: ${repl:-none}"; [ "$repl" = streaming ] || { echo "FAIL(4): replica not streaming"; ok=0; }
[ $ok = 1 ] && echo "DRILL PASS $(date -Iseconds)" || { echo "DRILL FAIL $(date -Iseconds)"; exit 1; }
