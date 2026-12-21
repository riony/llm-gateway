#!/usr/bin/env bash
# Tests for scripts/ops/llmgw-install-public-cert: throwaway root -> intermediate ->
# leaves, a fake gateway (openssl s_server on localhost), a fake tagged checkout with a
# fake ctl. Touches nothing outside its temp dir. Run by test_install_public_cert.py.
set -uo pipefail
REPO_ROOT=$(cd "$(dirname "$0")/../.." && pwd)
SCRIPT=$REPO_ROOT/scripts/ops/llmgw-install-public-cert
SRC_FP=$REPO_ROOT/gateway/llm_gateway
T=$(mktemp -d); trap 'pkill -f "s_server.*$T" 2>/dev/null; rm -rf "$T"' EXIT
cd "$T"
pass=0 failn=0
t() { if [ "$1" = 0 ]; then pass=$((pass+1)); echo "PASS $2"; else failn=$((failn+1)); echo "FAIL $2"; sed 's/^/    /' "$T/out" | tail -5; fi; }

# --- PKI
o() { openssl "$@" >/dev/null 2>&1 || { echo "openssl $* failed"; exit 2; }; }
o req -x509 -newkey ec -pkeyopt ec_paramgen_curve:P-256 -nodes -keyout root.key -out root.crt -days 3650 \
  -subj "/CN=B Test Root" -addext basicConstraints=critical,CA:true -addext keyUsage=critical,keyCertSign,cRLSign
o req -newkey ec -pkeyopt ec_paramgen_curve:P-256 -nodes -keyout int.key -out int.csr -subj "/CN=B Test DV CA"
printf 'basicConstraints=critical,CA:true,pathlen:0\nkeyUsage=critical,keyCertSign,cRLSign\n' > int.ext
o x509 -req -in int.csr -CA root.crt -CAkey root.key -CAcreateserial -out int.crt -days 3000 -extfile int.ext
o req -newkey ec -pkeyopt ec_paramgen_curve:P-256 -nodes -keyout int2.key -out int2.csr -subj "/CN=Other CA"
o x509 -req -in int2.csr -CA root.crt -CAkey root.key -CAcreateserial -out int2.crt -days 3000 -extfile int.ext
leaf() {  # name days san [ca]
    local ca=${4:-int}
    o req -newkey ec -pkeyopt ec_paramgen_curve:P-256 -nodes -keyout "$1.key" -out "$1.csr" -subj "/CN=$3"
    printf 'subjectAltName=DNS:%s\nextendedKeyUsage=serverAuth\nbasicConstraints=CA:false\n' "$3" > "$1.ext"
    o x509 -req -in "$1.csr" -CA "$ca.crt" -CAkey "$ca.key" -CAcreateserial -out "$1.leaf" -days "$2" -extfile "$1.ext"
    cat "$1.leaf" "$ca.crt" > "$1.full"
}
leaf old 5 '*.example.test'
leaf new 400 '*.example.test'
leaf wronghost 400 '*.other.test'
leaf short 10 '*.example.test'
leaf otherca 400 '*.example.test' int2
openssl pkey -in new.key -aes256 -passout pass:x -out new.enc.key 2>/dev/null

# --- installed state + fake gateway + fake checkout
mkdir -p cfg repo/gateway/llm_gateway repo/scripts/ops
cp old.full cfg/gw.crt; chmod 664 cfg/gw.crt; cp old.key cfg/gw.key; chmod 600 cfg/gw.key
PORT=$(python3 -c 'import socket; s=socket.socket(); s.bind(("127.0.0.1",0)); print(s.getsockname()[1])')
printf '[gateway]\nbind_port = %s\n[tls]\ncert_file = "%s/cfg/gw.crt"\nkey_file = "%s/cfg/gw.key"\n' "$PORT" "$T" "$T" > cfg/config.toml
cat > serve.sh <<EOF
#!/bin/bash
pkill -f "s_server.*-accept 127.0.0.1:$PORT " 2>/dev/null; sleep 0.3
openssl s_server -quiet -www -accept 127.0.0.1:$PORT -cert $T/cfg/gw.crt -key $T/cfg/gw.key -cert_chain $T/cfg/gw.crt </dev/null >/dev/null 2>&1 &
sleep 0.6
EOF
chmod +x serve.sh; ./serve.sh
cp "$SRC_FP/fingerprint.py" "$SRC_FP/__init__.py" repo/gateway/llm_gateway/
echo "gateway/llm_gateway" > repo/gateway/runtime-fingerprint.paths
cat > repo/scripts/ops/llm-gateway-ctl <<EOF
#!/bin/bash
[ "\$1" = handover ] || exit 2
echo handover >> $T/ctl-calls
[ -e $T/ctl-fail ] && { echo "fake handover failure" >&2; exit 1; }
$T/serve.sh
EOF
chmod +x repo/scripts/ops/llm-gateway-ctl
git -C repo init -q && git -C repo add -A && git -C repo -c user.name=t -c user.email=t@t commit -qm init && git -C repo tag v9.9.9

export LLM_GATEWAY_CONFIG=$T/cfg/config.toml LLMGW_REPO=$T/repo CERT_HOST=llm.example.test CAFILE=$T/root.crt PUBLIC_CONNECT=127.0.0.1:$PORT
run() { "$SCRIPT" "$@" >"$T/out" 2>&1; }
fp() { openssl x509 -noout -fingerprint -sha256 -in "$1" | cut -d= -f2; }
served() { echo | openssl s_client -connect 127.0.0.1:$PORT -servername llm.example.test 2>/dev/null | openssl x509 -noout -fingerprint -sha256 | cut -d= -f2; }
OLD=$(sha256sum cfg/gw.crt cfg/gw.key)
unchanged() { [ "$(sha256sum cfg/gw.crt cfg/gw.key)" = "$OLD" ] && [ ! -e ctl-calls ]; }

run --cert new.full --key new.key;                         r=$?; grep -q "DRY RUN passed" out && unchanged; t $(( r || $? )) "dry run, full chain: passes, nothing changed"
run --cert new.leaf --key new.key;                         r=$?; grep -q "reusing the installed file's 1 intermediate" out && unchanged; t $(( r || $? )) "dry run, leaf only: reuses the installed intermediates"
run --cert new.leaf --key new.key --chain int.crt;         r=$?; grep -q "2 certificate(s)" out && unchanged; t $(( r || $? )) "dry run, leaf + --chain bundle"
run --cert wronghost.full --key wronghost.key;             r=$?; [ $r = 1 ] && grep -q "does not cover llm.example.test" out && unchanged; t $? "wrong hostname refused"
run --cert new.full --key old.key;                         r=$?; [ $r = 1 ] && grep -q "key does not match" out && unchanged; t $? "key mismatch refused"
run --cert new.full --key new.enc.key;                     r=$?; [ $r = 1 ] && grep -q "encrypted" out && unchanged; t $? "encrypted key refused"
run --cert short.full --key short.key;                     r=$?; [ $r = 1 ] && grep -q "within 30 days" out && unchanged; t $? "short validity refused"
run --cert old.full --key old.key;                         r=$?; [ $r = 1 ] && grep -q "does not expire later" out && unchanged; t $? "same certificate refused"
run --cert otherca.leaf --key otherca.key;                 r=$?; [ $r = 1 ] && grep -q "pass --chain" out && unchanged; t $? "leaf from another CA without a bundle refused"
run --cert otherca.leaf --key otherca.key --chain int.crt; r=$?; [ $r = 1 ] && grep -q "chain does not verify" out && unchanged; t $? "wrong bundle: chain does not verify"
cat new.leaf root.crt > new.nointer                         # review of eba958f: intermediate missing
run --cert new.nointer --key new.key;                      r=$?; [ $r = 1 ] && grep -q "chain does not verify" out && unchanged; t $? "missing intermediate: chain does not verify"
echo "# local edit" >> repo/gateway/llm_gateway/fingerprint.py
run --cert new.full --key new.key --apply;                 r=$?; [ $r = 1 ] && grep -q "do not match v9.9.9" out && unchanged; t $? "apply from unreleased runtime files refused before installing"
git -C repo checkout -q -- gateway/llm_gateway/fingerprint.py
touch ctl-fail
run --cert new.full --key new.key --apply;                 r=$?; [ $r = 1 ] && grep -q "hand-over failed.*Rollback: cp -p" out && [ "$(served)" = "$(fp old.leaf)" ]; t $? "failed hand-over: exit 1 with the rollback, old cert still served"
eval "$(grep -o "Rollback: .*" out | head -1 | sed 's/^Rollback: //')" >/dev/null 2>&1 || true   # ctl still failing: restores files only
rm -f ctl-fail ctl-calls; ./serve.sh
[ "$(sha256sum cfg/gw.crt cfg/gw.key)" = "$OLD" ]; t $? "the printed rollback restores the archived pair"
run --cert new.leaf --key new.key --apply;                 r=$?
[ $r = 0 ] && grep -q "^DONE" out && [ "$(served)" = "$(fp new.leaf)" ] && [ "$(stat -c %a cfg/gw.crt)" = 664 ] && [ "$(stat -c %a cfg/gw.key)" = 600 ] \
  && [ "$(grep -c 'BEGIN CERTIFICATE' cfg/gw.crt)" = 2 ] && [ "$(ls cfg/archive | wc -l)" -ge 2 ]; t $? "apply: archived, installed (modes kept, full chain), handed over, served + verified"
echo | openssl s_client -connect 127.0.0.1:$PORT -servername llm.example.test -verify_return_error -verify_hostname llm.example.test -CAfile root.crt >/dev/null 2>&1; t $? "a strict client verifies the installed gateway"
echo "install-public-cert: $pass passed, $failn failed"
exit $(( failn > 0 ))
