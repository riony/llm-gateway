#!/usr/bin/env bash
# Deploy the runtime files the CLUSTER reads to the head's working copy (v0.3.30).
#
# Workers boot from $cluster_llm_gateway_home on the head (worker.pbs, the
# _backends launchers, worker_submit.sh, models/*.toml). That copy is not a git
# checkout and nothing kept it level with the deployed tag: on 2026-09-10 the
# owner's pbs edits went live there uncommitted, and a tag deploy on 2026-09-11
# silently resurrected a hand-deleted model file on GATEWAY_HOST. This makes the head
# follow the same tag as GATEWAY_HOST, file by file, for the paths git owns — and only
# those: the owner's scratch jobs under pbs/ and experiments under models/ are
# never touched or deleted.
#
#   head_sync <repo> <before-sha> <after-sha> <target> [--dry-run]
#     target = user@host:/path  or  /local/path (tests)
#   Steps: (1) rsync every file tracked at <after> under pbs/ models/ scripts/
#          (2) delete on the target the files git removed between before and after
#              within those paths (a fresh deploy passes before=after: no deletions)
SYNC_PATHS="pbs models scripts"
# v0.4.0: HEAD_SYNC_RSYNC_EXTRA (unset = unchanged) adds rsync options; the read-only tree
# for identity groups passes --chmod=Dgo-w,Fgo-w (its accounts share our POSIX group).

head_sync() {
    local repo="$1" before="$2" after="$3" target="$4" dry="${5:-}"
    local list rsh="" rflag=""
    [ "$dry" = "--dry-run" ] && rflag="--dry-run"
    list=$(mktemp)
    git -C "$repo" ls-tree -r --name-only "$after" -- $SYNC_PATHS > "$list" || { rm -f "$list"; return 1; }
    case "$target" in *:*) rsh="ssh -o BatchMode=yes -o ConnectTimeout=15 -o ControlPath=none" ;; esac
    if [ -n "$rsh" ]; then
        rsync -a ${HEAD_SYNC_RSYNC_EXTRA:-} --files-from="$list" -e "$rsh" --timeout=60 $rflag "$repo/" "$target/" || { rm -f "$list"; return 1; }
    else
        rsync -a ${HEAD_SYNC_RSYNC_EXTRA:-} --files-from="$list" $rflag "$repo/" "$target/" || { rm -f "$list"; return 1; }
    fi
    rm -f "$list"
    if [ "$before" != "$after" ] && git -C "$repo" cat-file -e "$before^{commit}" 2>/dev/null; then
        local del
        del=$(git -C "$repo" diff --no-renames --name-only --diff-filter=D "$before" "$after" -- $SYNC_PATHS | sed 's/^/rm -f -- /')
        if [ -n "$del" ]; then
            if [ -n "$rflag" ]; then echo "would delete on target:"; echo "$del"; return 0; fi
            case "$target" in
                *:*) ssh -o BatchMode=yes -o ConnectTimeout=15 -o ControlPath=none "${target%%:*}" "cd '${target#*:}' && $(echo "$del" | tr '\n' ';')" ;;
                *)   (cd "$target" && eval "$(echo "$del" | tr '\n' ';')") ;;
            esac
        fi
    fi
    return 0
}
