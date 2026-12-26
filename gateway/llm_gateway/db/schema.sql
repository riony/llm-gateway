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

-- v5 (v0.3.64): the worker registered that it runs priority scheduling. The gateway
-- sends per-user priority only to such workers, so the flag must survive a registry
-- read from Postgres.
ALTER TABLE workers ADD COLUMN IF NOT EXISTS priority_scheduling boolean NOT NULL DEFAULT false;
INSERT INTO schema_version (version, note) VALUES (5, 'workers.priority_scheduling (request priority)')
    ON CONFLICT (version) DO NOTHING;

-- v6 (v0.3.66): request-priority estimates (responses that reported no usage), mirrored
-- from each gateway's SQLite like usage, so a promoted standby counts them too. Kept
-- apart from usage: never in reports or billing. Identity = (src_gateway, src_id).
CREATE TABLE IF NOT EXISTS priority_estimates (
    id          bigserial PRIMARY KEY,
    ts          bigint NOT NULL,
    grp         text NOT NULL,
    username    text NOT NULL,
    model       text NOT NULL,
    tokens      bigint NOT NULL,
    src_gateway text,
    src_id      bigint
);
CREATE UNIQUE INDEX IF NOT EXISTS idx_prio_est_src ON priority_estimates (src_gateway, src_id) WHERE src_id IS NOT NULL;
CREATE INDEX IF NOT EXISTS idx_prio_est_ts ON priority_estimates (ts);
INSERT INTO schema_version (version, note) VALUES (6, 'priority_estimates mirror (request priority)')
    ON CONFLICT (version) DO NOTHING;

-- v7 (v0.4.0): per-group submit identity. One row per PBS job the gateway submitted
-- AS ANOTHER cluster account (a group with submit_mode = "identity"), written at
-- submit time by the submitting gateway and read by every cancel path on either
-- gateway, so a later config change can never pick a different account or key for a
-- job. A NEW table only: v0.3.66 code never reads it, so the schema stays compatible
-- with a rollback. Jobs submitted as the gateway's own account have no row.
CREATE TABLE IF NOT EXISTS job_identities (
    jobid_short  text PRIMARY KEY,
    grp          text NOT NULL,
    account      text NOT NULL,
    key_id       text NOT NULL,
    claim_id     text NOT NULL,
    gateway_id   text NOT NULL DEFAULT '',
    submitted_at timestamptz NOT NULL DEFAULT now()
);
INSERT INTO schema_version (version, note) VALUES (7, 'job_identities (per-group submit identity, v0.4.0)')
    ON CONFLICT (version) DO NOTHING;

-- v8 (v0.4.2 portal foundation, the internal user-platform plan): the request's id, whether
-- the response reported usage, its shape, how it ended and its event timings (ms after
-- the body was read). Nullable, additive: rows before v8 stay NULL = unknown, and v0.4.0
-- code never reads them.
ALTER TABLE usage ADD COLUMN IF NOT EXISTS request_id        text;
ALTER TABLE usage ADD COLUMN IF NOT EXISTS usage_quality     text;
ALTER TABLE usage ADD COLUMN IF NOT EXISTS stream            boolean;
ALTER TABLE usage ADD COLUMN IF NOT EXISTS finish_reason     text;
ALTER TABLE usage ADD COLUMN IF NOT EXISTS error_class       text;
ALTER TABLE usage ADD COLUMN IF NOT EXISTS t_boot_ready_ms   integer;
ALTER TABLE usage ADD COLUMN IF NOT EXISTS t_dispatched_ms   integer;
ALTER TABLE usage ADD COLUMN IF NOT EXISTS t_first_byte_ms   integer;
ALTER TABLE usage ADD COLUMN IF NOT EXISTS t_first_output_ms integer;
ALTER TABLE usage ADD COLUMN IF NOT EXISTS t_last_output_ms  integer;
ALTER TABLE usage ADD COLUMN IF NOT EXISTS t_closed_ms       integer;
CREATE INDEX IF NOT EXISTS idx_usage_reqid ON usage (request_id) WHERE request_id IS NOT NULL;
INSERT INTO schema_version (version, note) VALUES (8, 'usage request_id, usage_quality, shape, finish, event timings (v0.4.2 portal foundation)')
    ON CONFLICT (version) DO NOTHING;

-- v9 (Phase B slice B1, shipped dark; the internal user-platform plan):
-- the free scheme's OWN account store. Scheme tokens (prefix lgu_) live only here and
-- legacy tokens (tokens.json) never do; an lgu_ token fails closed when this store cannot
-- be read and never falls back to the legacy store. Accounts are an immutable UUID; the
-- AD account name is a display/login attribute; the verified external identity (AD GUID)
-- is its own row. Additive: v0.4.x code never reads these tables.
CREATE TABLE IF NOT EXISTS scheme_accounts (
    account_id          uuid PRIMARY KEY,
    username            text NOT NULL,                 -- AD sAMAccountName (attribute, not identity)
    display_name        text,
    created_at          timestamptz NOT NULL DEFAULT now(),
    closed_at           timestamptz,                   -- owner action; never automatic
    -- independent suspension reasons (NULL = not suspended for that reason)
    susp_eligibility    text,
    susp_administrative text,
    susp_aup            text,
    last_eligible_at    timestamptz,
    unknown_since       timestamptz                    -- first 'unknown' in an unbroken run
);
CREATE INDEX IF NOT EXISTS idx_scheme_accounts_username ON scheme_accounts (lower(username));

CREATE TABLE IF NOT EXISTS scheme_identities (
    kind        text NOT NULL,                         -- 'ad' now, 'oidc' later
    issuer      text NOT NULL,                         -- AD domain / OIDC issuer
    subject     text NOT NULL,                         -- AD objectGUID / OIDC sub
    account_id  uuid NOT NULL REFERENCES scheme_accounts (account_id),
    sid         text,                                  -- AD objectSid, recorded, not the key
    verified_at timestamptz NOT NULL DEFAULT now(),
    proof       text NOT NULL,                         -- 'cluster-drop:<cluster>'
    PRIMARY KEY (kind, issuer, subject)
);
CREATE INDEX IF NOT EXISTS idx_scheme_identities_account ON scheme_identities (account_id);

CREATE TABLE IF NOT EXISTS scheme_tokens (
    hash           text PRIMARY KEY,                   -- sha256 hex of the token
    prefix         text NOT NULL UNIQUE,               -- first 12 characters, for display and audit
    account_id     uuid NOT NULL REFERENCES scheme_accounts (account_id),
    created_at     timestamptz NOT NULL DEFAULT now(),
    expires_at     timestamptz NOT NULL,
    revoked_at     timestamptz,
    revoked_reason text,
    last_used_at   timestamptz
);
-- one token per person: at most one unrevoked token per account
CREATE UNIQUE INDEX IF NOT EXISTS idx_scheme_tokens_one_active ON scheme_tokens (account_id) WHERE revoked_at IS NULL;

CREATE TABLE IF NOT EXISTS scheme_aup_versions (
    version     text PRIMARY KEY,
    sha256      text NOT NULL,
    body        text NOT NULL,
    created_at  timestamptz NOT NULL DEFAULT now(),
    active_from timestamptz,                           -- NULL = not in force (drafts)
    retired_at  timestamptz
);
-- at most one version in force
CREATE UNIQUE INDEX IF NOT EXISTS idx_scheme_aup_active ON scheme_aup_versions ((true))
    WHERE active_from IS NOT NULL AND retired_at IS NULL;

CREATE TABLE IF NOT EXISTS scheme_aup_acceptances (
    account_id  uuid NOT NULL REFERENCES scheme_accounts (account_id),
    version     text NOT NULL REFERENCES scheme_aup_versions (version),
    accepted_at timestamptz NOT NULL DEFAULT now(),
    PRIMARY KEY (account_id, version)
);

CREATE TABLE IF NOT EXISTS scheme_invitations (            -- the closed pilot's allowlist
    username   text PRIMARY KEY,                       -- lower-case AD account name
    invited_by text NOT NULL,
    invited_at timestamptz NOT NULL DEFAULT now(),
    note       text,
    used_at    timestamptz,
    revoked_at timestamptz
);

CREATE TABLE IF NOT EXISTS scheme_challenges (             -- L2 cluster-login proofs
    code_hash    text PRIMARY KEY,                     -- sha256 of the code; the code is never stored
    session_hash text NOT NULL,                        -- the browser session the challenge is bound to
    username     text NOT NULL,                        -- the claimed AD account name (lower case)
    purpose      text NOT NULL,                        -- 'register' | 'replace'
    created_at   timestamptz NOT NULL DEFAULT now(),
    expires_at   timestamptz NOT NULL,
    consumed_at  timestamptz,
    cluster      text,                                 -- where the proof was found
    attested_uid bigint
);

CREATE TABLE IF NOT EXISTS scheme_eligibility_checks (
    id         bigserial PRIMARY KEY,
    account_id uuid REFERENCES scheme_accounts (account_id),
    username   text NOT NULL,
    cluster    text NOT NULL,
    checked_at timestamptz NOT NULL DEFAULT now(),
    outcome    text NOT NULL CHECK (outcome IN ('eligible', 'ineligible', 'unknown')),
    detail     text
);
CREATE INDEX IF NOT EXISTS idx_scheme_elig_account ON scheme_eligibility_checks (account_id, checked_at);

CREATE TABLE IF NOT EXISTS scheme_audit (                  -- every mutation; never secrets
    id           bigserial PRIMARY KEY,
    ts           timestamptz NOT NULL DEFAULT now(),
    actor        text NOT NULL,
    action       text NOT NULL,
    account_id   uuid,
    token_prefix text,
    detail       jsonb
);

-- store revision: bumped in the same transaction as every token / account change, so the
-- gateways' verification caches can tell whether they are current
CREATE TABLE IF NOT EXISTS scheme_revision (
    id       int PRIMARY KEY CHECK (id = 1),
    revision bigint NOT NULL
);
INSERT INTO scheme_revision (id, revision) VALUES (1, 0) ON CONFLICT (id) DO NOTHING;
INSERT INTO schema_version (version, note) VALUES (9, 'scheme account store: accounts, identities, lgu_ tokens, AUP, invitations, challenges, eligibility, audit (Phase B B1, dark)')
    ON CONFLICT (version) DO NOTHING;

-- v10 (Phase B slice B2a): the worker enforces its per-job key (a flag registered by the
-- worker itself; never key material). The proxy then sends that key and no client
-- credential. Additive: older code ignores the column.
ALTER TABLE workers ADD COLUMN IF NOT EXISTS worker_key boolean NOT NULL DEFAULT false;
INSERT INTO schema_version (version, note) VALUES (10, 'workers.worker_key (per-job worker keys, Phase B B2a)')
    ON CONFLICT (version) DO NOTHING;

-- Replacement verification: non-routable readiness survives gateways and markers.
DO $$ BEGIN
    IF EXISTS (SELECT 1 FROM pg_constraint WHERE conrelid = 'workers'::regclass
               AND conname = 'workers_state_check' AND pg_get_constraintdef(oid) NOT LIKE '%verifying%') THEN
        ALTER TABLE workers DROP CONSTRAINT workers_state_check;
        ALTER TABLE workers ADD CONSTRAINT workers_state_check
            CHECK (state IN ('pending', 'verifying', 'ready', 'failed', 'stopped'));
    END IF;
END $$;
INSERT INTO schema_version (version, note) VALUES (11, 'quarantined replacement worker state')
ON CONFLICT (version) DO NOTHING;

-- v12 (Phase B slice B2.1, shipped disabled; docs/B2_SLOTS.md): account-wide concurrency
-- slots. One row = the one outstanding generation request of a scheme account on one
-- canonical model, across tokens, aliases, API formats, workers and gateways. Every write is a
-- compare-and-set on the generation (never reused) and the holder; a dispatched slot is
-- released only on evidence that the engine finished (docs/B2_SLOTS.md section 3).
CREATE SEQUENCE IF NOT EXISTS scheme_slot_generation;
CREATE TABLE IF NOT EXISTS scheme_slots (
    account_id       uuid NOT NULL REFERENCES scheme_accounts (account_id),
    model            text NOT NULL,                    -- canonical served name, after alias resolution
    request_id       text NOT NULL,                    -- gateway-generated, fixed length
    generation       bigint NOT NULL,
    holder           text NOT NULL,                    -- gateway instance host.pid.nonce
    state            text NOT NULL CHECK (state IN ('reserved', 'dispatched', 'uncertain')),
    route            text NOT NULL,
    worker           text,                             -- job id, set at dispatch
    acquired_at      timestamptz NOT NULL DEFAULT now(),
    dispatched_at    timestamptz,
    renewed_at       timestamptz NOT NULL DEFAULT now(),
    uncertain_reason text,
    PRIMARY KEY (account_id, model)
);
CREATE INDEX IF NOT EXISTS scheme_slots_holder ON scheme_slots (holder);
-- Only the transitions that are not acquire -> dispatch -> release; never prompt or token content.
CREATE TABLE IF NOT EXISTS scheme_slot_events (
    id          bigserial PRIMARY KEY,
    ts          timestamptz NOT NULL DEFAULT now(),
    account_id  uuid NOT NULL,
    model       text NOT NULL,
    request_id  text,
    generation  bigint,
    event       text NOT NULL,                         -- uncertain | auto_released | operator_released
    actor       text NOT NULL,
    detail      jsonb NOT NULL DEFAULT '{}'
);
CREATE INDEX IF NOT EXISTS scheme_slot_events_account ON scheme_slot_events (account_id, ts);
INSERT INTO schema_version (version, note) VALUES (12, 'scheme_slots: account-wide concurrency slots (Phase B B2.1, disabled)')
    ON CONFLICT (version) DO NOTHING;

-- v13 (B4 follow-up, owner decision 2026-10-23, docs/B2_SLOTS.md section 3a): the priority cost
-- of a request whose gateway died survives the crash. Before dispatch the slot row carries
-- NUMBERS ONLY (never prompt or response content): the gateway's request id (the ledger's
-- usage.request_id), the caller's group, the prompt estimate (body bytes / 4 without inline
-- media), the requested max_tokens, and the weighted charge computed from them. Freeing a
-- dispatched or uncertain slot on evidence or by an operator writes that charge as ONE priority
-- estimate in the same transaction, keyed by ('slot', generation); a reserved slot is never
-- charged. Estimates carry the request id so a scorer counts at most one record per request
-- (reported usage replaces an estimate; of two estimates the larger counts).
ALTER TABLE scheme_slots ADD COLUMN IF NOT EXISTS grp               text;
ALTER TABLE scheme_slots ADD COLUMN IF NOT EXISTS request_ref       text;
ALTER TABLE scheme_slots ADD COLUMN IF NOT EXISTS est_prompt_tokens bigint;
ALTER TABLE scheme_slots ADD COLUMN IF NOT EXISTS est_max_tokens    bigint;
ALTER TABLE scheme_slots ADD COLUMN IF NOT EXISTS est_tokens        bigint;
ALTER TABLE priority_estimates ADD COLUMN IF NOT EXISTS request_id  text;
ALTER TABLE priority_estimates ADD COLUMN IF NOT EXISTS quality     text;     -- null: the serving gateway's own estimate; 'slot_release'
INSERT INTO schema_version (version, note) VALUES (13, 'crash charge: slot estimate inputs, estimate request_id and quality')
    ON CONFLICT (version) DO NOTHING;

-- v14 (history readiness, docs/PRIORITY_HISTORY_READINESS.md): each gateway's audit of its own
-- Postgres mirror. Every SOURCE_AUDIT_SECONDS a gateway compares (count, sum of rowids) of its
-- SQLite usage and estimate rows with since_ts <= ts <= cut_ts against its rows here (src_id =
-- rowid, same ts); only a match advances current_through to cut_ts. A reader trusts another
-- gateway's history only up to that gateway's current_through. Numbers only, no content.
CREATE TABLE IF NOT EXISTS priority_sources (
    src_gateway     text PRIMARY KEY,           -- the writer identity (usage.src_gateway)
    gateway_id      text NOT NULL DEFAULT '',   -- host.pid of the process that audited last
    checked_at      bigint NOT NULL,            -- epoch seconds
    since_ts        bigint NOT NULL,
    cut_ts          bigint NOT NULL,
    local_usage     bigint NOT NULL,
    pg_usage        bigint NOT NULL,
    local_estimates bigint NOT NULL,
    pg_estimates    bigint NOT NULL,
    current_through bigint                      -- every row of this source with ts <= this is here; never moves back
);
INSERT INTO schema_version (version, note) VALUES (14, 'priority_sources: per-gateway mirror audit (history readiness)')
    ON CONFLICT (version) DO NOTHING;

-- v15 (AD integration week, C1-C3; AD plan 2026-10-30 rev 3.4). Additive and nullable; v0.7.x
-- code never reads the new columns. ONE guarded block: it runs once (gated on schema_version),
-- all or nothing, with a lock_timeout so it fails and is retried at the next start instead of
-- queueing behind live traffic, and takes no lock at all once applied (migrate() runs this file
-- at every gateway start, on both gateways, concurrently during a hand-over).
--   C1  scheme_accounts.last_token_change_revision: the revision of the account's last token
--       issue, replacement, revocation or deletion, or of an operator identity resolution
--       (monotonic, never cleared); scheme_challenges.
--       revision_at_start: the committed revision the challenge saw. A proof is stale when its
--       account changed after the challenge started. Existing accounts are backfilled with
--       the revision at migration time (each predates any challenge recorded afterwards).
--   C3  row triggers on scheme_tokens keep last_token_change_revision truthful for ANY
--       writer (an older gateway, an older CLI, manual SQL): insert, a change of revoked_at,
--       or delete (deleting tokens stays unsupported; the trigger only records it);
--       metadata-only updates (last_used_at) do not fire. They bump scheme_revision under
--       its row lock, so their values follow commit order. A database migrated by a
--       pre-release v15 (no delete trigger, a function that does not record deletes, or no
--       scheme_identity_releases) is not repaired by this block (it is gated on version 15):
--       the scheme guard refuses it. The function is created OR REPLACED, so a block that
--       does run installs this body.
--   C2  scheme_identities.identity_status (complete | incomplete | sid_conflict) and its time
--       and detail, kept apart from the eligibility fields (the nightly 14-day rule never
--       reads them).
--   Refusal audit: scheme_challenges.refusal_reason, set when a refused enrolment retires
--       its challenge.
--   Identity resolution (AD follow-up item 10): scheme_identity_releases, one row per GUID
--       or SID an operator resolution took off an account (lower-case issuer, GUID lower,
--       SID upper) with the resolution's revision; a NEW account is not created with a
--       released GUID or SID from a challenge that started before the release (the
--       account-level revision covers existing accounts; unrelated people are not affected).
DO $v15$
BEGIN
    IF EXISTS (SELECT 1 FROM schema_version WHERE version = 15) THEN
        RETURN;
    END IF;
    PERFORM set_config('lock_timeout', '5s', true);
    ALTER TABLE scheme_accounts   ADD COLUMN IF NOT EXISTS last_token_change_revision bigint;
    ALTER TABLE scheme_challenges ADD COLUMN IF NOT EXISTS revision_at_start bigint;
    ALTER TABLE scheme_challenges ADD COLUMN IF NOT EXISTS refusal_reason text;
    ALTER TABLE scheme_identities ADD COLUMN IF NOT EXISTS identity_status text;
    ALTER TABLE scheme_identities ADD COLUMN IF NOT EXISTS identity_status_at timestamptz;
    ALTER TABLE scheme_identities ADD COLUMN IF NOT EXISTS identity_status_detail text;
    CREATE TABLE IF NOT EXISTS scheme_identity_releases (
        issuer      text        NOT NULL,
        kind        text        NOT NULL CHECK (kind IN ('guid', 'sid')),
        value       text        NOT NULL,
        revision    bigint      NOT NULL,
        account_id  uuid        NOT NULL,
        released_at timestamptz NOT NULL DEFAULT now()
    );
    CREATE INDEX IF NOT EXISTS scheme_identity_releases_value ON scheme_identity_releases (kind, value);
    UPDATE scheme_accounts SET last_token_change_revision = (SELECT revision FROM scheme_revision WHERE id = 1)
     WHERE last_token_change_revision IS NULL;
    BEGIN
        CREATE OR REPLACE FUNCTION scheme_token_change_v15() RETURNS trigger LANGUAGE plpgsql AS $f$
        DECLARE r bigint;
        BEGIN
            UPDATE scheme_revision SET revision = revision + 1 WHERE id = 1 RETURNING revision INTO r;
            UPDATE scheme_accounts SET last_token_change_revision = r
             WHERE account_id = CASE WHEN TG_OP = 'DELETE' THEN OLD.account_id ELSE NEW.account_id END;
            RETURN NULL;
        END $f$;
    EXCEPTION WHEN unique_violation THEN NULL;                         -- a concurrent first run
    END;
    BEGIN
        CREATE TRIGGER scheme_tokens_change_ins AFTER INSERT ON scheme_tokens
            FOR EACH ROW EXECUTE FUNCTION scheme_token_change_v15();
    EXCEPTION WHEN duplicate_object THEN NULL;
    END;
    BEGIN
        CREATE TRIGGER scheme_tokens_change_rev AFTER UPDATE OF revoked_at ON scheme_tokens
            FOR EACH ROW WHEN (OLD.revoked_at IS DISTINCT FROM NEW.revoked_at)
            EXECUTE FUNCTION scheme_token_change_v15();
    EXCEPTION WHEN duplicate_object THEN NULL;
    END;
    BEGIN
        CREATE TRIGGER scheme_tokens_change_del AFTER DELETE ON scheme_tokens
            FOR EACH ROW EXECUTE FUNCTION scheme_token_change_v15();
    EXCEPTION WHEN duplicate_object THEN NULL;
    END;
    INSERT INTO schema_version (version, note)
    VALUES (15, 'AD C1-C3: token-change revisions + triggers, challenge revision_at_start and refusal, identity_status and releases')
    ON CONFLICT (version) DO NOTHING;
END
$v15$;
