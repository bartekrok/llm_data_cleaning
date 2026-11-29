-- Schema for the LLM data-cleaning experiment harness.
-- See plan §5.2 and §9.
--
-- `runs`       = real / thesis experiment results (query these for matrices)
-- `qa_runs`    = CI / preflight / free-model smoke logs (kept separate)
-- `qa_sessions`= one row per QA invocation (groups qa_runs)

CREATE TABLE IF NOT EXISTS test_cases (
    id              SERIAL PRIMARY KEY,
    test_name       TEXT NOT NULL UNIQUE,
    scenario        TEXT NOT NULL,
    raw_value       TEXT NOT NULL,
    scope           TEXT[] NOT NULL,
    expected_state  TEXT NOT NULL,
    expected_value  TEXT,
    notes           TEXT
);

CREATE INDEX IF NOT EXISTS test_cases_scenario_idx ON test_cases(scenario);

CREATE TABLE IF NOT EXISTS runs (
    id                    BIGSERIAL PRIMARY KEY,
    experiment_id         TEXT NOT NULL,
    experiment_name       TEXT NOT NULL,
    ts                    TIMESTAMPTZ NOT NULL DEFAULT now(),
    model_name            TEXT NOT NULL,
    prompt_variant        TEXT NOT NULL,
    mode                  TEXT NOT NULL,
    temperature           REAL NOT NULL,
    repetition_idx        INT NOT NULL,
    test_case_id          INT REFERENCES test_cases(id) ON DELETE SET NULL,
    test_name             TEXT NOT NULL,
    raw_value             TEXT,
    scope_size            INT,
    suite                 TEXT,
    actual_state          TEXT,
    actual_value          TEXT,
    actual_message        TEXT,
    actual_confidence     REAL,
    expected_state        TEXT NOT NULL,
    expected_value        TEXT,
    is_correct            BOOLEAN,
    failure_mode          TEXT,
    latency_ms            INT,
    tokens_in             INT,
    tokens_out            INT,
    cost_usd              NUMERIC(10, 6),
    response_format_used  TEXT,
    provider              TEXT,
    seed                  INT,
    raw_response          JSONB
);

-- Idempotent upgrade for DBs created before `suite` existed.
ALTER TABLE runs ADD COLUMN IF NOT EXISTS suite TEXT;

CREATE INDEX IF NOT EXISTS runs_experiment_idx        ON runs(experiment_id);
CREATE INDEX IF NOT EXISTS runs_experiment_name_idx   ON runs(experiment_name);
CREATE INDEX IF NOT EXISTS runs_model_idx             ON runs(model_name);
CREATE INDEX IF NOT EXISTS runs_test_case_idx         ON runs(test_case_id);
CREATE INDEX IF NOT EXISTS runs_prompt_variant_idx    ON runs(prompt_variant);
CREATE INDEX IF NOT EXISTS runs_failure_mode_idx      ON runs(failure_mode);
CREATE INDEX IF NOT EXISTS runs_mode_idx              ON runs(mode);
CREATE INDEX IF NOT EXISTS runs_suite_idx             ON runs(suite);

CREATE TABLE IF NOT EXISTS qa_sessions (
    id              TEXT PRIMARY KEY,
    started_at      TIMESTAMPTZ NOT NULL DEFAULT now(),
    finished_at     TIMESTAMPTZ,
    trigger_source  TEXT NOT NULL,
    git_sha         TEXT,
    suite           TEXT,
    case_limit      INT,
    model_mode      TEXT NOT NULL,
    status          TEXT NOT NULL DEFAULT 'running',
    summary         JSONB
);

CREATE INDEX IF NOT EXISTS qa_sessions_started_idx ON qa_sessions(started_at DESC);
CREATE INDEX IF NOT EXISTS qa_sessions_status_idx  ON qa_sessions(status);

-- Same shape as `runs`, plus session linkage. Never mixed into thesis queries.
CREATE TABLE IF NOT EXISTS qa_runs (
    id                    BIGSERIAL PRIMARY KEY,
    qa_session_id         TEXT NOT NULL REFERENCES qa_sessions(id) ON DELETE CASCADE,
    experiment_id         TEXT NOT NULL,
    experiment_name       TEXT NOT NULL,
    ts                    TIMESTAMPTZ NOT NULL DEFAULT now(),
    model_name            TEXT NOT NULL,
    prompt_variant        TEXT NOT NULL,
    mode                  TEXT NOT NULL,
    temperature           REAL NOT NULL,
    repetition_idx        INT NOT NULL,
    test_case_id          INT REFERENCES test_cases(id) ON DELETE SET NULL,
    test_name             TEXT NOT NULL,
    raw_value             TEXT,
    scope_size            INT,
    suite                 TEXT,
    actual_state          TEXT,
    actual_value          TEXT,
    actual_message        TEXT,
    actual_confidence     REAL,
    expected_state        TEXT NOT NULL,
    expected_value        TEXT,
    is_correct            BOOLEAN,
    failure_mode          TEXT,
    latency_ms            INT,
    tokens_in             INT,
    tokens_out            INT,
    cost_usd              NUMERIC(10, 6),
    response_format_used  TEXT,
    provider              TEXT,
    seed                  INT,
    raw_response          JSONB
);

CREATE INDEX IF NOT EXISTS qa_runs_session_idx          ON qa_runs(qa_session_id);
CREATE INDEX IF NOT EXISTS qa_runs_experiment_idx       ON qa_runs(experiment_id);
CREATE INDEX IF NOT EXISTS qa_runs_experiment_name_idx  ON qa_runs(experiment_name);
CREATE INDEX IF NOT EXISTS qa_runs_model_idx            ON qa_runs(model_name);

-- Thesis result matrices (query `runs` only).
CREATE OR REPLACE VIEW runs_summary AS
SELECT
    experiment_id,
    experiment_name,
    model_name,
    prompt_variant,
    mode,
    temperature,
    suite,
    COUNT(*)                                                   AS n_runs,
    SUM(CASE WHEN is_correct THEN 1 ELSE 0 END)                AS n_correct,
    ROUND(AVG(CASE WHEN is_correct THEN 1.0 ELSE 0.0 END)::numeric, 4) AS accuracy,
    SUM(CASE WHEN failure_mode = 'parse_error' THEN 1 ELSE 0 END) AS n_parse_errors,
    SUM(CASE WHEN failure_mode = 'api_error'   THEN 1 ELSE 0 END) AS n_api_errors,
    ROUND(AVG(latency_ms)::numeric, 1)                         AS avg_latency_ms,
    ROUND(SUM(cost_usd)::numeric, 4)                           AS total_cost_usd
FROM runs
GROUP BY experiment_id, experiment_name, model_name, prompt_variant, mode, temperature, suite;

CREATE OR REPLACE VIEW v_accuracy_model_scenario AS
SELECT
    r.experiment_id,
    r.experiment_name,
    r.model_name,
    COALESCE(tc.scenario, 'unknown') AS scenario,
    r.suite,
    COUNT(*) AS n,
    ROUND(AVG(CASE WHEN r.is_correct THEN 1.0 ELSE 0.0 END)::numeric, 4) AS accuracy
FROM runs r
LEFT JOIN test_cases tc ON tc.id = r.test_case_id
GROUP BY r.experiment_id, r.experiment_name, r.model_name, COALESCE(tc.scenario, 'unknown'), r.suite;

CREATE OR REPLACE VIEW v_accuracy_model_prompt AS
SELECT
    experiment_id,
    experiment_name,
    model_name,
    prompt_variant,
    suite,
    COUNT(*) AS n,
    ROUND(AVG(CASE WHEN is_correct THEN 1.0 ELSE 0.0 END)::numeric, 4) AS accuracy
FROM runs
GROUP BY experiment_id, experiment_name, model_name, prompt_variant, suite;

CREATE OR REPLACE VIEW v_accuracy_model_mode AS
SELECT
    experiment_id,
    experiment_name,
    model_name,
    mode,
    suite,
    COUNT(*) AS n,
    ROUND(AVG(CASE WHEN is_correct THEN 1.0 ELSE 0.0 END)::numeric, 4) AS accuracy
FROM runs
GROUP BY experiment_id, experiment_name, model_name, mode, suite;

-- QA mirrors (never join these into thesis matrices by accident).
CREATE OR REPLACE VIEW qa_runs_summary AS
SELECT
    qa_session_id,
    experiment_id,
    experiment_name,
    model_name,
    prompt_variant,
    mode,
    temperature,
    suite,
    COUNT(*) AS n_runs,
    SUM(CASE WHEN is_correct THEN 1 ELSE 0 END) AS n_correct,
    ROUND(AVG(CASE WHEN is_correct THEN 1.0 ELSE 0.0 END)::numeric, 4) AS accuracy,
    SUM(CASE WHEN failure_mode = 'api_error' THEN 1 ELSE 0 END) AS n_api_errors,
    ROUND(AVG(latency_ms)::numeric, 1) AS avg_latency_ms,
    ROUND(SUM(cost_usd)::numeric, 4) AS total_cost_usd
FROM qa_runs
GROUP BY qa_session_id, experiment_id, experiment_name, model_name, prompt_variant, mode, temperature, suite;
