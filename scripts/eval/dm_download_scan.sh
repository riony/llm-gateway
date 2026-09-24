#!/bin/bash
# dm_download_scan.sh — runs ON the head. Lists active download jobs (datamover/
# *_DL / download_* / dl_*) with per-job target dir, current/total GiB, speed
# (MB/s, 25s sample) and ETA (hrs). Prints one pipe-delimited row per job.
set -u
GS=/MODEL_STORE/llm-models
shared storage=/MODEL_STORE/llm-models
declare -A TOTAL=(
  [deepseek-v4-pro-fp8]=1496 [deepseek-v4-flash-fp8]=274
  [nemotron-3-ultra-550b-fp8]=563 [nemotron-3.5-lightning-30b-bf16]=62
  [muse-glimmer-30b]=60 [qwen3.8-27b-fp8]=31
)
# Explicit job-name → weights-dir (download job names don't always match the
# dir; add an entry for each known download job so target + total resolve).
declare -A JOB_DIR=(
  [DSV4PRO_FP8_DL]=deepseek-v4-pro-fp8
  [DSV4FLASH_FP8_DL]=deepseek-v4-flash-fp8
  [NEMOTRON_ULTRA_DL]=nemotron-3-ultra-550b-fp8
  [NEMOTRON_LIGHT_DL]=nemotron-3.5-lightning-30b-bf16
  [MUSE_DL]=muse-glimmer-30b
)
size_of(){ local n="$1" b=0; for base in "$GS" "$shared storage"; do
  b=$(du -sb "$base/$n" 2>/dev/null | cut -f1)
  [ -n "${b:-}" ] && [ "$b" -gt 0 ] && { echo "$b"; return; }; done; echo 0; }

/opt/pbs/bin/qstat -u CLUSTER_USER 2>/dev/null | awk 'NR>2{print $1, $3, $10}' |
while read -r jid q dqst; do
  fname=$( /opt/pbs/bin/qstat -f "$jid" </dev/null 2>/dev/null | awk -F'= ' '/[[:space:]]+Job_Name/{print $2; exit}' )
  case "$fname $q" in
    *_DL*|*download_*|*dl_*|*datamover*) ;;
    *) continue ;;
  esac
  nm="${fname:-$jid}"
  node=$( /opt/pbs/bin/qstat -f "$jid" </dev/null 2>/dev/null | awk -F'= ' '/exec_host/{print $2}' | cut -d/ -f1 )
  # full (unabbreviated) queue name from qstat -f
  qfull=$( /opt/pbs/bin/qstat -f "$jid" </dev/null 2>/dev/null | awk -F'= ' '/[[:space:]]+Queue/{print $2; exit}' )
  [ -n "${qfull:-}" ] && q="$qfull"
  # resolve target dir: explicit job map first, then DEST in the pbs file, then fallback
  dest=""
  if [ -n "${JOB_DIR[$nm]:-}" ]; then
    dest="$shared storage/${JOB_DIR[$nm]}"
  else
    f="$HOME/CHECKOUT_ROOT/llm-gateway/pbs/${nm}.pbs"
    [ -f "$f" ] && dest=$(grep -oE '^DEST=[^[:space:]]+' "$f" | head -1 | cut -d= -f2-)
  fi
  [ -z "$dest" ] && dest="$shared storage/${nm}"
  dname=$(basename "$dest")
  cur=$( size_of "$dname" )
  sleep 25
  cur2=$( size_of "$dname" )
  speed=$(( (cur2 - cur) / 25 ))
  sp=$( [ "$speed" -gt 0 ] && awk "BEGIN{printf \"%.1f\", $speed/1048576}" || echo 0.0 )
  t="${TOTAL[$dname]:-0}"
  tb=$(( t * 1073741824 ))
  eta=""
  if [ "$t" -gt 0 ] && [ "$speed" -gt 0 ]; then
    rem=$(( (tb - cur2) / speed )); [ "$rem" -lt 0 ] && rem=0
    eta=$( awk "BEGIN{printf \"%.1f\", $rem/3600}" )
  fi
  cg=$( awk "BEGIN{printf \"%.1f\", $cur2/1073741824}" )
  printf '%s|%s|%s|%s|%s|%s|%s|%s|%s|%s\n' \
    "$jid" "$nm" "$node" "$q" "$dest" "$cg" "$t" "$sp" "$eta" "$dqst"
done