-- llm-gateway Postgres schema — Phase 1 (durable state layer). Version 1.
-- Applied idempotently by llm_gateway.db.migrate. Every table mirrors an
-- existing file/SQLite store so dual-write can run with the files still live.
-- Nothing here is authoritative until the Phase 1 cutover (plan §6, invariant 2).

CREATE TABLE IF NOT EXISTS schema_version (
    version     integer PRIMARY KEY,
    applied_at  timestamptz NOT NULL DEFAULT now(),
    note        text
);

-- ---------------------------------------------------------------- tokens ---
-- Mirrors TokenRecord (tokens.json). hash+prefix only, never plaintext.
CREATE TABLE IF NOT EXISTS tokens (
    prefix          text PRIMARY KEY,               -- 12-char "lgw_xxxxxxxx"
    hash            text NOT NULL UNIQUE,
    username        text NOT NULL,
    grp             text NOT NULL,
    role            text NOT NULL CHECK (role IN ('member','admin','owner','dev')),
    label           text,
    allowed_models  jsonb NOT NULL DEFAULT '[]'::jsonb,   -- per-token ACL (D6 / Phase 1 note)
    created_at      timestamptz NOT NULL,
    revoked_at      timestamptz,
    updated_at      timestamptz NOT NULL DEFAULT now()
);
CREATE INDEX IF NOT EXISTS idx_tokens_user   ON tokens (username);
CREATE INDEX IF NOT EXISTS idx_tokens_group  ON tokens (grp) WHERE revoked_at IS NULL;

-- APPEND-ONLY. The revocation guardrail's durable record (plan §12a, D6).
-- Same fields as the tokens.json.audit JSONL line; `details` keeps the rest.
CREATE TABLE IF NOT EXISTS token_audit (
    id          bigserial PRIMARY KEY,
    ts          timestamptz NOT NULL,
    action      text NOT NULL,                      -- issue | revoke | set_group | set_allowed_models | ...
    actor       text NOT NULL,                      -- "cli:CLUSTER_USER" | "api:<user>"
    username    text,
    prefix      text,
    details     jsonb NOT NULL DEFAULT '{}'::jsonb
);
CREATE INDEX IF NOT EXISTS idx_token_audit_ts     ON token_audit (ts);
CREATE INDEX IF NOT EXISTS idx_token_audit_prefix ON token_audit (prefix);
-- No UPDATE/DELETE on the audit table, ever — enforced, not documented.
-- (TRUNCATE does not fire row triggers: the production app role must NOT be
--  granted TRUNCATE on token_audit — see ops notes; tests use it to reset.)
CREATE OR REPLACE FUNCTION token_audit_immutable() RETURNS trigger LANGUAGE plpgsql AS $$
BEGIN RAISE EXCEPTION 'token_audit is append-only'; END $$;
DROP TRIGGER IF EXISTS token_audit_no_update ON token_audit;
CREATE TRIGGER token_audit_no_update BEFORE UPDATE OR DELETE ON token_audit
    FOR EACH ROW EXECUTE FUNCTION token_audit_immutable();

-- ----------------------------------------------------------------- usage ---
-- Mirrors usage.db `usage` (1.44 M rows). Same columns, same indexes.
CREATE TABLE IF NOT EXISTS usage (
    id                bigserial PRIMARY KEY,
    ts                bigint NOT NULL,              -- epoch seconds, as in SQLite
    username          text NOT NULL,
    grp               text NOT NULL,
    token_prefix      text NOT NULL,
    model             text NOT NULL,
    prompt_tokens     integer NOT NULL DEFAULT 0,
    completion_tokens integer NOT NULL DEFAULT 0,
    cached_tokens     integer NOT NULL DEFAULT 0,
    latency_ms        integer NOT NULL DEFAULT 0,
    status            integer NOT NULL,
    jobid             text NOT NULL DEFAULT '',
    requested_model   text,
    src_id            bigint                        -- SQLite rowid during dual-write / backfill (parity checks)
);
CREATE INDEX IF NOT EXISTS idx_usage_ts    ON usage (ts);
CREATE INDEX IF NOT EXISTS idx_usage_grp   ON usage (grp, ts);
CREATE INDEX IF NOT EXISTS idx_usage_user  ON usage (username, ts);
CREATE INDEX IF NOT EXISTS idx_usage_jobid ON usage (jobid, ts);
CREATE UNIQUE INDEX IF NOT EXISTS idx_usage_src ON usage (src_id) WHERE src_id IS NOT NULL;

-- Mirrors usage.db `job_history`.
CREATE TABLE IF NOT EXISTS job_history (
    id               bigserial PRIMARY KEY,
    jobid            text NOT NULL,
    jobid_short      text NOT NULL,
    group_name       text,
    pbs_project      text,
    model            text,
    served_name      text,
    host             text,
    state            text,
    started_at       text,
    ended_at         text,
    end_reason       text,
    walltime_used    text,
    tokens_served    bigint,
    prompt_tokens    bigint,
    completion_tokens bigint,
    request_count    bigint,
    gpu_count        integer,
    gpu_memory_util  double precision,
    error_summary    text,
    pbs_exit_code    integer,
    raw_pbs_stats    text,
    src_id           bigint
);
CREATE INDEX IF NOT EXISTS idx_jobhist_jobid ON job_history (jobid_short);
CREATE INDEX IF NOT EXISTS idx_jobhist_group ON job_history (group_name, started_at);
CREATE INDEX IF NOT EXISTS idx_jobhist_model ON job_history (model, started_at);
CREATE INDEX IF NOT EXISTS idx_jobhist_state ON job_history (state, started_at);
CREATE UNIQUE INDEX IF NOT EXISTS idx_jobhist_src ON job_history (src_id) WHERE src_id IS NOT NULL;

-- --------------------------------------------------------------- workers ---
-- Mirrors state/workers/<jobid>.json (the registry). One row per registry
-- file; multi-model jobs have several rows sharing jobid (reg_file differs).
CREATE TABLE IF NOT EXISTS workers (
    reg_file             text PRIMARY KEY,          -- registry basename, e.g. "51755.json" / "50459__qwen3-4b.json"
    jobid                text NOT NULL,
    model                text NOT NULL,
    served_model_name    text NOT NULL,
    host                 text NOT NULL,
    port                 integer NOT NULL,
    state                text NOT NULL CHECK (state IN ('pending','ready','failed','stopped')),
    started_at           text,
    last_activity        bigint,
    idle_timeout_minutes integer NOT NULL DEFAULT 60,
    walltime_seconds     bigint NOT NULL DEFAULT 0,
    grp                  text NOT NULL DEFAULT 'gateway-admin',
    heartbeat_at         timestamptz NOT NULL DEFAULT now(),   -- Phase 2 self-registration writes this
    updated_at           timestamptz NOT NULL DEFAULT now()
);
CREATE INDEX IF NOT EXISTS idx_workers_served ON workers (served_model_name, state);
CREATE INDEX IF NOT EXISTS idx_workers_jobid  ON workers (jobid);

-- Replaces the `<served>.submitting` marker. Keyed to permit N concurrent
-- submissions per served name (plan Phase 2 correction — a unique key on
-- served_name alone would hard-code the R7 one-worker ceiling into the DB).
CREATE TABLE IF NOT EXISTS submit_leases (
    served_name  text NOT NULL,
    slot         integer NOT NULL DEFAULT 0,        -- replica slot; 0 today, 1..N with Phase 3
    owner        text NOT NULL,                     -- gateway_id
    grp          text,
    acquired_at  timestamptz NOT NULL DEFAULT now(),
    expires_at   timestamptz NOT NULL,
    PRIMARY KEY (served_name, slot)
);
CREATE INDEX IF NOT EXISTS idx_leases_expiry ON submit_leases (expires_at);

INSERT INTO schema_version (version, note) VALUES (1, 'Phase 1: tokens, token_audit (append-only), usage, job_history, workers, submit_leases')
    ON CONFLICT (version) DO NOTHING;

-- v2: audit dedupe key so a backfill from tokens.json.audit and the live mirror
-- can never double an entry (sha256 of the canonical JSON line).
ALTER TABLE token_audit ADD COLUMN IF NOT EXISTS src_hash text;
CREATE UNIQUE INDEX IF NOT EXISTS idx_token_audit_src ON token_audit (src_hash) WHERE src_hash IS NOT NULL;
INSERT INTO schema_version (version, note) VALUES (2, 'token_audit.src_hash dedupe key for backfill')
    ON CONFLICT (version) DO NOTHING;

-- v3: src ids are only unique PER WRITER. Two gateways (GATEWAY_HOST + the standby) each
-- have their own SQLite rowid space starting at 1; a bare unique(src_id) would
-- silently drop the second writer's rows via ON CONFLICT DO NOTHING (found in
-- review 2026-09-07). Key = (src_gateway, src_id). Existing rows all came from
-- GATEWAY_HOST (parity proved the standby had written none).
ALTER TABLE usage        ADD COLUMN IF NOT EXISTS src_gateway text;
ALTER TABLE job_history  ADD COLUMN IF NOT EXISTS src_gateway text;
UPDATE usage       SET src_gateway = 'GATEWAY_HOST' WHERE src_gateway IS NULL AND src_id IS NOT NULL;
UPDATE job_history SET src_gateway = 'GATEWAY_HOST' WHERE src_gateway IS NULL AND src_id IS NOT NULL;
DROP INDEX IF EXISTS idx_usage_src;
DROP INDEX IF EXISTS idx_jobhist_src;
CREATE UNIQUE INDEX IF NOT EXISTS idx_usage_src   ON usage       (src_gateway, src_id) WHERE src_id IS NOT NULL;
CREATE UNIQUE INDEX IF NOT EXISTS idx_jobhist_src ON job_history (src_gateway, src_id) WHERE src_id IS NOT NULL;
INSERT INTO schema_version (version, note) VALUES (3, 'src_gateway dimension on usage/job_history src ids (two-writer safety)')
    ON CONFLICT (version) DO NOTHING;

-- v4: worker self-registration (Phase 2). Rows written by a worker's own POST
-- are source='self' with a fresh heartbeat; rows copied from the shared storage registry
-- by the gateway's refresh() are source='mirror'. The mirror never overwrites a
-- self-registered row, so shadow mode can compare the two honestly.
ALTER TABLE workers ADD COLUMN IF NOT EXISTS source text NOT NULL DEFAULT 'mirror';
CREATE INDEX IF NOT EXISTS idx_workers_source ON workers (source, heartbeat_at);
INSERT INTO schema_version (version, note) VALUES (4, 'workers.source (self|mirror) for self-registration shadow')
    ON CONFLICT (version) DO NOTHING;
