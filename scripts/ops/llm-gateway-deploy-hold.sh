#!/usr/bin/env bash
# Deploy hold marker (v0.3.29) — sourced by llm-gateway-pull; also testable alone.
#   deploy_hold_write  <file> <sha> <tag>   record that <sha> (tag <tag>) failed to deploy
#   deploy_hold_active <file> <sha>         0 = hold in force for <sha>; 1 = no hold (a
#                                           stale hold for a different sha is removed)
# Release condition: origin's newest tag resolves to a DIFFERENT commit than the
# one that failed. A hold never outlives the tag it names.
deploy_hold_write() {
    local file="$1" sha="$2" tag="${3:-}"
    mkdir -p "$(dirname "$file")"
    printf '%s %s %s\n' "$sha" "$tag" "$(date -Iseconds)" > "$file"
}
deploy_hold_active() {
    local file="$1" sha="$2" held
    [ -f "$file" ] || return 1
    held=$(awk 'NR==1{print $1}' "$file")
    if [ -n "$held" ] && [ "$held" = "$sha" ]; then
        return 0
    fi
    rm -f -- "$file"        # a different tag is newest now: release
    return 1
}
