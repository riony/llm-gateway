# B2.0 contract probe: one arm = one engine started by the PRODUCTION launch code, probed by
# driver.py, then stopped. Sourced by b2c.pbs (real) and dryrun.sh (apptainer stubbed).
# Needs D (probe directory) and KEYDIR (key + hdr from llmgw_worker_key.py derive).
#
# The launch is worker.pbs's own: worker_toml_env.sh is worker.pbs lines 57-343 at v0.6.3
# (TOML reader, validation, backend source; no registry code) and the call sequence below is
# worker.pbs's Boot section. SGLang arms get the priority flags the gateway's enforce mode
# passes (priority.launch_env: LLMGW_PRIORITY_SCHEDULING=1, threshold 50, default 20).

arm_prepare() {
    local arm="$1" A="$2"
    set +u
    export MODEL_TOML="$D/arms/$arm.toml" LLM_GATEWAY_HOME=/home/CLUSTER_USER/llm-gateway
    export LLM_GATEWAY_BACKEND_DIR="$D/backends" GPUS_PER_NODE=1 IDLE_TIMEOUT_MINUTES=0
    case "$arm" in
        sglang-*) export LLMGW_PRIORITY_SCHEDULING=1 LLMGW_PRIORITY_PREEMPT_THRESHOLD=50 LLMGW_PRIORITY_DEFAULT=20 ;;
    esac
    # shellcheck disable=SC1091
    source "$D/worker_toml_env.sh" || { echo "worker.pbs TOML setup failed"; return 3; }
    VLLM_LOG="$A/server.log"
    export VLLM_LOG LLMGW_WORKER_KEY_FILE="$KEYDIR/key" LLMGW_WORKER_HDR_FILE="$KEYDIR/hdr"
}

arm_launch() {
    vllm_setup_env || { echo "setup_env failed"; return 4; }
    APPTAINERENV_LLMGW_WORKER_KEY="$(tr -d '[:space:]' < "${LLMGW_WORKER_KEY_FILE}")"
    export APPTAINERENV_LLMGW_WORKER_KEY LLMGW_WORKER_HDR_FILE
    vllm_start_ray_cluster "${GPUS_PER_NODE}"
    vllm_wait_ray_cluster "$(( NNODES * GPUS_PER_NODE ))"
    vllm_launch_server
}

run_arm() {
    local arm="$1" A="$2" t ready=0
    arm_prepare "$arm" "$A" || return $?
    arm_launch || return $?
    # the argv from the model path on (the key travels in the environment, never the argv)
    tr '\0' '\n' < "/proc/${VLLM_PID}/cmdline" 2>/dev/null | sed -n '/--model/,$p' | tr '\n' ' ' > "$A/args.txt"
    t=$(date +%s)
    vllm_wait_server_ready && ready=1
    echo "ready=${ready} after $(( $(date +%s) - t ))s on ${HEAD_IP}:${PORT}"
    if [ "${ready}" = 1 ]; then
        T_HOST="${HEAD_IP}" T_PORT="${PORT}" T_HDR="${LLMGW_WORKER_HDR_FILE}" T_ARM="${arm}" \
        T_FAMILY="${arm%%-*}" T_MODEL="${SERVED_NAME}" T_OUT="$A/results.json" \
            python3 "$D/driver.py" > "$A/driver.out" 2>&1
        echo "driver rc=$?"
        echo "${PORT}" > "$A/port"           # ours: settle() waits for it to close
    fi
    vllm_cleanup
}

# Processes of THIS job only: its session (orphans keep the session id). Never matched by user
# or by pattern across the node: a SCHEDULER_QUEUE node can also run this account's course-101 worker.
session_leftovers() {
    local sid
    sid="$(ps -o sid= -p $$ | tr -d ' ')"
    ps -s "${sid}" -o pid=,args= 2>/dev/null \
        | grep -E 'b2c-probe|sglang|vllm|llmgw_vllm_auth|apptainer|squashfuse' \
        | grep -vE "grep -E|ps -s" || true
}

settle() {
    local A="$1" i left port
    port="$(cat "$A/port" 2>/dev/null || echo 0)"
    for i in $(seq 1 24); do
        left="$(session_leftovers)"
        if [ -z "${left}" ] && ! (exec 3<>"/dev/tcp/127.0.0.1/${port}") 2>/dev/null; then
            echo "settled after $(( (i - 1) * 5 ))s"
            return 0
        fi
        sleep 5
    done
    echo "leftovers after 120s (this job's session only):"
    echo "${left}" | cut -c1-160
    echo "${left}" | awk '{print $1}' | xargs -r kill -KILL 2>/dev/null
    sleep 10
    [ -z "$(session_leftovers)" ]
}
