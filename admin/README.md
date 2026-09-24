# gateway-admin

Per-user bearer token management for the LLM gateway. The CLI is bundled
in the `llm_gateway` package — after `uv pip install -e gateway/` it lives
at `gateway/.venv/bin/gateway-admin` and is also installable system-wide.

## Quick reference

```bash
# Mint a token for a user. The plaintext is printed exactly ONCE.
gateway-admin issue --user alice --label claude-code

# List active tokens (use --all to include revoked)
gateway-admin list
gateway-admin list --user alice -v

# Revoke by user (all of their tokens) or by prefix (one specific token)
gateway-admin revoke --user alice
gateway-admin revoke --prefix lgw_abcdef

# Summary
gateway-admin show
```

## Storage

Tokens are stored as SHA-256 hashes in a JSON file at
`~/.config/llm-gateway/tokens.json` (mode 0600). The plaintext is never
persisted and cannot be recovered after issuance. Revocation flips a
`revoked_at` timestamp; the hash is kept so the prefix stays referenceable
in audit/list output.

The gateway reloads the file on mtime change, so `issue`/`revoke` take
effect within one request without restarting the gateway.

## File format

```json
{
  "tokens": [
    {
      "user":       "alice",
      "label":      "claude-code",
      "hash":       "<hex sha256>",
      "prefix":     "lgw_abcdef…",
      "created_at": "2026-06-27T15:00:00+00:00",
      "revoked_at": null
    }
  ]
}
```

## Path resolution

```
1. --tokens-file FLAG
2. $LLM_GATEWAY_TOKENS_FILE
3. [auth].tokens_file in $LLM_GATEWAY_CONFIG / ./config.toml / ~/.config/llm-gateway/config.toml
4. ~/.config/llm-gateway/tokens.json   (default)
```
