#!/bin/bash
###############################################################################
# doctor.sh — preflight + smoke for the LLM gateway stack
#
# Walks the project's external dependencies and reports pass/fail/warn for
# each check. Exits non-zero if any check is FAIL; warnings don't fail the
# run. Designed to be the first thing you run when "something feels off."
#
# Usage:
#   bash scripts/doctor.sh                  # check local + cluster
#   bash scripts/doctor.sh --quick          # skip the worker-submit dry-run
#
# Checks (in order):
#   1. local: tokens file + mode 0600
#   2. local: TLS cert exists + not expiring < 30 days
#   3. local: gateway venv installed + entry points present
#   4. local: gateway systemd unit (active + enabled)
#   5. ssh to cluster head (passwordless)
#   6. ssh ControlMaster (alive or can be started cleanly)
#   7. cluster: PBS module loads, qstat works
#   8. cluster: registry dir writable
#   9. cluster: weights dir exists with safetensors
#  10. cluster: SIF files present (vllm.sif + sglang.sif)
#  11. local: every models/*.toml parses + required keys present
#  12. local: worker_submit dry-run for default model (no qsub)
###############################################################################
set -u

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT="$(cd "${SCRIPT_DIR}/.." && pwd)"
CLUSTER_USER="${CLUSTER_USER:-CLUSTER_USER}"
# Head address comes from scripts/cluster-head.env (single source of truth);
# an explicit CLUSTER=/CLUSTER_HOST= in the environment still overrides it.
_CHE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/./cluster-head.env"
[ -f "$_CHE" ] && . "$_CHE"
CLUSTER_HOST="${CLUSTER_HOST:-$CLUSTER_HEAD}"
QUICK=0

while [ $# -gt 0 ]; do
    case "$1" in
        --quick) QUICK=1; shift ;;
        -h|--help) sed -n '2,18p' "$0"; exit 0 ;;
        *) echo "ERROR: unknown flag: $1" >&2; exit 2 ;;
    esac
done

# -- color + status helpers --------------------------------------------------
if [ -t 1 ]; then GRN=$'\e[32m'; YLW=$'\e[33m'; RED=$'\e[31m'; OFF=$'\e[0m';
else GRN=""; YLW=""; RED=""; OFF=""; fi
FAIL=0
WARN=0
ok()    { printf "  ${GRN}OK${OFF}    %s\n" "$*"; }
warn()  { printf "  ${YLW}WARN${OFF}  %s\n" "$*"; WARN=$((WARN+1)); }
fail()  { printf "  ${RED}FAIL${OFF}  %s\n" "$*"; FAIL=$((FAIL+1)); }
section() { printf "\n=== %s ===\n" "$*"; }

# -- 1. tokens file -----------------------------------------------------------
section "tokens.json"
TF="${LLM_GATEWAY_TOKENS_FILE:-${HOME}/.config/llm-gateway/tokens.json}"
if [ -f "${TF}" ]; then
    mode=$(stat -c "%a" "${TF}" 2>/dev/null || echo "?")
    if [ "${mode}" = "600" ]; then
        ok "${TF} (mode 0600)"
    else
        warn "${TF} mode ${mode} (expected 0600 — chmod 0600 fixes it)"
    fi
    active=$(python3 -c "import json; d=json.load(open('${TF}')); print(sum(1 for t in d.get('tokens',[]) if not t.get('revoked_at')))" 2>/dev/null || echo "?")
    if [ "${active}" = "0" ]; then
        warn "no ACTIVE tokens — gateway auth will fall back to 'open' mode"
    else
        ok "${active} active token(s)"
    fi
else
    warn "${TF} not present — gateway will run open-auth unless dev tokens are configured"
fi

# -- 2. TLS cert --------------------------------------------------------------
section "TLS cert"
CRT="${HOME}/.config/llm-gateway/tls.crt"
if [ -f "${CRT}" ]; then
    if ! command -v openssl >/dev/null 2>&1; then
        warn "openssl not installed — skipping cert expiry check"
    else
        end=$(openssl x509 -in "${CRT}" -noout -enddate 2>/dev/null | cut -d= -f2)
        end_epoch=$(date -d "${end}" +%s 2>/dev/null || echo 0)
        now_epoch=$(date +%s)
        days_left=$(( (end_epoch - now_epoch) / 86400 ))
        if [ "${days_left}" -lt 0 ]; then
            fail "cert EXPIRED ${days_left} days ago"
        elif [ "${days_left}" -lt 30 ]; then
            warn "cert expires in ${days_left} days — rotate soon"
        else
            ok "cert valid for ${days_left} more days"
        fi
        sans=$(openssl x509 -in "${CRT}" -noout -ext subjectAltName 2>/dev/null | grep -oE 'IP[^,]*|DNS[^,]*' | tr '\n' ' ')
        ok "SAN: ${sans}"
    fi
else
    warn "${CRT} not present (production secondary needs this — only relevant if you're on a TLS-serving host)"
fi

# -- 3. gateway venv + entry points -------------------------------------------
section "gateway venv"
VENV="${PROJECT}/gateway/.venv"
if [ -d "${VENV}" ]; then
    ok "${VENV} exists"
    for ep in llm-gateway gateway-admin; do
        if [ -x "${VENV}/bin/${ep}" ]; then
            ok "entry point: ${ep}"
        else
            fail "missing entry point: ${VENV}/bin/${ep} — run 'uv pip install -e gateway/'"
        fi
    done
else
    warn "gateway venv not installed locally — only matters on workstation/secondary"
fi

# -- 4. systemd unit ----------------------------------------------------------
section "systemd --user llm-gateway"
if systemctl --user list-unit-files 2>/dev/null | grep -q llm-gateway; then
    state=$(systemctl --user is-active llm-gateway 2>/dev/null || echo unknown)
    enabled=$(systemctl --user is-enabled llm-gateway 2>/dev/null || echo unknown)
    if [ "${state}" = "active" ]; then
        ok "service: active (enabled=${enabled})"
    else
        fail "service: ${state} (expected active)"
    fi
else
    warn "unit not installed locally — only matters on hosts that run a gateway"
fi

# -- 5. ssh to cluster head ---------------------------------------------------
section "ssh ${CLUSTER_USER}@${CLUSTER_HOST}"
if ssh -o BatchMode=yes -o ConnectTimeout=8 \
       "${CLUSTER_USER}@${CLUSTER_HOST}" 'echo ok' >/dev/null 2>&1; then
    ok "passwordless ssh to cluster head"
else
    fail "cannot ssh to ${CLUSTER_USER}@${CLUSTER_HOST} in BatchMode (key-based) — gateway can't qsub workers"
    SKIP_REMOTE=1
fi

# -- 6. ssh ControlMaster -----------------------------------------------------
section "ssh ControlMaster"
SOCK="/tmp/llm-gateway-master.sock"
if [ -S "${SOCK}" ]; then
    if ssh -O check -o ControlPath="${SOCK}" "${CLUSTER_USER}@${CLUSTER_HOST}" >/dev/null 2>&1; then
        ok "master alive at ${SOCK}"
    else
        warn "${SOCK} present but master not responding — ssh.ensure_alive() will recreate on next request"
    fi
else
    warn "${SOCK} absent — first gateway call will create it"
fi

# -- 7. cluster PBS -----------------------------------------------------------
if [ -z "${SKIP_REMOTE:-}" ]; then
    section "cluster PBS"
    server=$(ssh -o BatchMode=yes "${CLUSTER_USER}@${CLUSTER_HOST}" \
         'source /etc/profile; module load pbs 2>/dev/null; qstat -Bf 2>&1 | head -1' 2>&1)
    if echo "${server}" | grep -qE 'Server:?'; then
        ok "qstat works (${server})"
    else
        fail "qstat failed on cluster — module pbs missing? cluster down? got: ${server}"
    fi
fi

# -- 8. registry dir ----------------------------------------------------------
if [ -z "${SKIP_REMOTE:-}" ]; then
    section "registry dir (shared storage)"
    REG="/home/${CLUSTER_USER}/CHECKOUT_ROOT/llm-gateway/state/workers"
    if ssh -o BatchMode=yes "${CLUSTER_USER}@${CLUSTER_HOST}" \
           "[ -d '${REG}' ] && [ -w '${REG}' ]" 2>/dev/null; then
        ok "${REG} exists and is writable"
        count=$(ssh -o BatchMode=yes "${CLUSTER_USER}@${CLUSTER_HOST}" \
                "ls '${REG}' 2>/dev/null | wc -l" 2>/dev/null || echo "?")
        ok "${count} live registry entries"
    else
        fail "${REG} missing or not writable — gateway can't see workers"
    fi
fi

# -- 9. weights dir -----------------------------------------------------------
if [ -z "${SKIP_REMOTE:-}" ]; then
    section "weights"
    WEIGHTS="/SHARED_STORAGE/${CLUSTER_USER}/llm-models/glm-5.2-fp8"
    safe_count=$(ssh -o BatchMode=yes "${CLUSTER_USER}@${CLUSTER_HOST}" \
                 "ls '${WEIGHTS}'/*.safetensors 2>/dev/null | wc -l" 2>/dev/null || echo 0)
    if [ "${safe_count}" -gt 100 ]; then
        ok "${WEIGHTS}: ${safe_count} safetensors files"
    else
        fail "${WEIGHTS}: only ${safe_count} safetensors files (expected ~141) — re-run stage_model.sh"
    fi
fi

# -- 10. SIF files ------------------------------------------------------------
if [ -z "${SKIP_REMOTE:-}" ]; then
    section "container SIFs"
    for sif in vllm.sif sglang.sif; do
        path="/SHARED_STORAGE/${CLUSTER_USER}/applications/containers/${sif}"
        # -L follows symlinks (the .sif files are symlinks to versioned filenames)
        size=$(ssh -o BatchMode=yes "${CLUSTER_USER}@${CLUSTER_HOST}" \
               "stat -Lc %s '${path}' 2>/dev/null" 2>/dev/null || echo 0)
        if [ "${size}" -gt 1000000000 ]; then
            human=$(numfmt --to=iec "${size}" 2>/dev/null || echo "${size}B")
            ok "${sif}: ${human}"
        else
            fail "${sif}: missing or truncated (run containers/build_${sif%.sif}_sif.sh)"
        fi
    done
fi

# -- 11. model TOMLs parse cleanly -------------------------------------------
section "model TOMLs"
for t in "${PROJECT}"/models/*.toml; do
    [ -f "${t}" ] || continue
    base=$(basename "${t}")
    out=$(python3 -c "
import tomllib, sys
d = tomllib.load(open('${t}','rb'))
required = [
    ('model','name'), ('model','weights_dir'),
    ('backend','name'), ('pbs','queue'), ('pbs','walltime'),
    ('backend_args','tensor_parallel_size'),
    ('gateway','served_model_name'),
]
missing = [f'[{s}].{k}' for s,k in required if k not in d.get(s,{})]
if missing: print('MISSING:', ','.join(missing))
else: print('OK')
" 2>&1)
    if [ "${out}" = "OK" ]; then
        ok "${base}"
    else
        fail "${base}: ${out}"
    fi
done

# -- 12. worker_submit dry-run -----------------------------------------------
if [ "${QUICK}" -eq 0 ] && [ -z "${SKIP_REMOTE:-}" ]; then
    section "worker_submit.sh dry-run"
    out=$(ssh -o BatchMode=yes "${CLUSTER_USER}@${CLUSTER_HOST}" \
          'source /etc/profile; LLM_GATEWAY_HOME=/home/'"${CLUSTER_USER}"'/CHECKOUT_ROOT/llm-gateway bash <gateway-checkout>/scripts/worker_submit.sh <gateway-checkout>/models/glm-5.2.toml --dry-run' 2>&1)
    if echo "${out}" | grep -q "^\[dry-run\] qsub"; then
        ok "worker_submit derives qsub flags from TOML"
    else
        fail "worker_submit dry-run errored: $(echo "${out}" | tail -5)"
    fi
fi

# -- summary ------------------------------------------------------------------
section "summary"
if [ "${FAIL}" -eq 0 ] && [ "${WARN}" -eq 0 ]; then
    printf "${GRN}ALL GREEN${OFF} — gateway stack ready\n"
    exit 0
elif [ "${FAIL}" -eq 0 ]; then
    printf "${YLW}${WARN} warning(s)${OFF}, 0 failures — gateway should work but check warnings\n"
    exit 0
else
    printf "${RED}${FAIL} failure(s)${OFF}, ${WARN} warning(s) — fix failures before submitting workers\n"
    exit 1
fi
