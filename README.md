# LLM Data Cleaning — master's thesis experiment harness

Compares 6 LLMs chosen for **type diversity and cost** (reasoners, flash/thinking,
cheap chat, open instruct, cheap closed generalist) plus 2 non-LLM baselines
(rapidfuzz, sentence-transformers) on `accept_rename`, `accept_no_rename`,
`decline`, `suggest`. See `llm_cleaner/experiments/_models.py` for IDs.

## Repository layout

```
.
├── docker-compose.yml          Postgres + ETL container
├── Dockerfile                  Python image used by docker-compose
├── requirements.txt
├── .env.example                Copy to .env and add OPENROUTER_API_KEY
├── db/init/01_schema.sql       Postgres schema (test_cases + runs)
├── harness.py                  CLI: seed / run / analyze / list
├── script.py                   Backwards-compatible shim (legacy folder mode)
├── llm_cleaner/
│   ├── prompts.py              P0..P4 + P_with_confidence prompt builders
│   ├── clients/                OpenRouter + fuzzy + embedding cleaners
│   ├── core.py                 RunContext + run_matrix + run_batch_matrix
│   ├── etl.py                  Postgres connection + insert + failure-mode classifier
│   ├── seed.py                 Walks CSV folders into test_cases rows
│   ├── analyze.py              Metrics + plots
│   └── experiments/            One file per experiment (exp01..exp08)
├── large_tests/                Sole evaluation corpus (representative pools → expected.jsonl)
│   ├── accept_* / suggestion / decline / mixed
│   └── scope_scaling/          cities_100..250 for exp06
├── data_sources/               12 representative external sources → processed pools
│   ├── manifest.json
│   ├── LABEL_MAPPING.md        Source → accept / suggest / decline contract
│   ├── processed/              Compact domain JSON committed for reproducibility
│   └── raw/                    Downloads (gitignored); refill via tools script
├── tools/representative_data/  fetch / normalize / load helpers
└── generate_data.py            Reproducible generator for large_tests/ (seed=42)
```

## Quick setup

Needs Docker (Postgres), Python 3.12+, and an [OpenRouter](https://openrouter.ai/)
API key (required even for `:free` models). The Docker database is published on
host port **5433** so it can run next to a local Postgres on 5432.

### 1. Environment + database

**Windows (PowerShell)**
```powershell
Copy-Item .env.example .env
# Edit .env and set OPENROUTER_API_KEY=sk-or-...
# POSTGRES_PORT defaults to 5433 (host). Change it if that port is taken.
docker compose up -d postgres
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
python harness.py seed
```

**Linux / macOS**
```bash
cp .env.example .env
# Edit .env and set OPENROUTER_API_KEY=sk-or-...
# POSTGRES_PORT defaults to 5433 (host). Change it if that port is taken.
docker compose up -d postgres
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python harness.py seed
```

Postgres applies `db/init/01_schema.sql` automatically on first boot
(`qa_sessions` / `qa_runs` / `runs` / `test_cases`).

### 2. Free try (recommended first run)

Confirm the harness + DB work with a mock LLM (**$0**, no OpenRouter calls),
then optionally hit OpenRouter’s free model (**$0** tokens, key still required):

**Windows (PowerShell)**
```powershell
python harness.py qa --model-mode mock --limit 1
python harness.py qa --model-mode free_model --limit 1
```

**Linux / macOS**
```bash
python harness.py qa --model-mode mock --limit 1
python harness.py qa --model-mode free_model --limit 1
```

Both write only to ``qa_runs`` (never thesis ``runs``).
`--limit 1` keeps the free-model pass tiny. CI’s default PR check is the mock
path (`tests/e2e/test_experiment_qa.py`); free-model QA is opt-in.

Free-model QA uses OpenRouter’s `openrouter/free` router, which stays on `:free`
models and fails over when one provider is temporarily rate-limited. Those
calls are paced under OpenRouter’s 20 requests/minute cap, retry `429` using
`Retry-After` / `X-RateLimit-Reset` / body metadata, and use a longer timeout.
Daily free quota is still 50 requests/day until the account has bought ~10
credits; those longer resets fail fast.

### 3. Thesis experiments (after the free try)

```powershell
python harness.py list
python harness.py run --experiment exp01_core_matrix --limit 5
python harness.py analyze --experiment-id <uuid> --out reports/
```

Full experiment list (drop `--limit` when you want the real thesis matrix —
default suite is **large** / `large_tests/`):

```powershell
python harness.py run --experiment exp01_core_matrix                  # RQ1 headline
python harness.py run --experiment exp02_prompt_ablation --limit 10   # dev mode
python harness.py run --experiment exp03_batch_vs_single
python harness.py run --experiment exp04_variance                     # 10 reps, RQ5
python harness.py run --experiment exp06_scope_scaling
python harness.py run --experiment exp07_baselines                    # local, no API cost
python harness.py run --experiment exp08_calibration                  # analyze-only over exp01
```

## Running experiments

Each `run` prints an `experiment_id` UUID at the end; pass it to
`analyze` to produce CSVs and PNGs under `reports/<experiment_id>/`.

The `--limit N` flag truncates the test set to N for development runs
and applies to every experiment.

### Corpus: large_tests/ only

All experiments read **`large_tests/`**, built from
`data_sources/processed/` (see `LABEL_MAPPING.md`). Use `--limit N` for cheap
smoke runs. `--suite small` / `all` still exist as aliases of the same tree;
`small` keeps 3-rep defaults for variance smoke, `large`/`all` use 1 rep.

Gold labels use predicate `expected.jsonl` (referent-based `one_of` / `empty` /
`same_referent_as_input`). The seeder maps the **primary** allowed entry into
`expected_state` / `expected_value` for the harness.

### Rebuild large_tests/

All eight evaluation domains load from `data_sources/processed/`. Suggest
rows are **held out from the source inventories** — see
`data_sources/LABEL_MAPPING.md`.

```bash
python -m tools.representative_data build   # fetch + normalize + labels (if needed)
python generate_data.py                     # rebuild large_tests/ (+ scope_scaling)
```

See also `data_sources/README.md` and `data_sources/ATTRIBUTION.md`.

## Database tables (thesis vs QA)

| Table | Purpose |
|-------|---------|
| `test_cases` | Seeded gold inputs |
| `runs` | **Thesis / real experiment results** — query these for matrices |
| `qa_sessions` / `qa_runs` | CI / mock / free-model smoke logs (kept separate) |

Handy views over thesis `runs`: `runs_summary`, `v_accuracy_model_scenario`,
`v_accuracy_model_prompt`, `v_accuracy_model_mode`. QA has `qa_runs_summary`.

Per-experiment **contracts** live in `llm_cleaner/qa/contracts.py`. If you change
an experiment’s scenarios / modes / prompts, update the contract in the same PR;
CI fails on drift and prints what to fix.

## Experiment registry

| Name | RQ | Models | Prompts | Modes | Reps | Notes |
|------|----|--------|---------|-------|------|-------|
| `exp01_core_matrix` | RQ1 | 6 | P_with_confidence | single | 3 (1 on large) | Headline accuracy + confidence; feeds exp08 |
| `exp02_prompt_ablation` | RQ2 | 6 | P0..P4 | single | 3 (1 on large) | 6 cases × 4 scenarios; is prompt > model? |
| `exp03_batch_vs_single` | RQ3a | 6 | P0 | batch ordered + input shuffle + scope shuffle | 3 (1 on large) | Same cases as exp01; no single (see exp01) |
| `exp04_variance` | RQ5 | 6 | P0 | single | 10 | Balanced 6×4 cases; T ∈ {0, 0.1, 0.7, 1.0} |
| `exp06_scope_scaling` | RQ3b | 6 | P0 | single | 3 (1 on large) | 100 inputs × scopes 100/150/200/250 |
| `exp07_baselines` | RQ4 | rapidfuzz + embed | n/a | single | 1 | Same cases as exp01; free, deterministic |
| `exp08_calibration` | RQ5 | — | analyze-only | — | — | ECE/reliability over exp01 runs (no LLM) |

To **swap which experiment runs you only change the `--experiment` flag** —
no code edits, no refactors. To override the model list without editing
code, set `LLM_MODELS="openai/gpt-oss-120b,openai/gpt-4.1-mini"`.

### Models (default)

| OpenRouter ID | Role |
| --- | --- |
| `openai/gpt-oss-120b` | Open reasoner (very cheap) |
| `deepseek/deepseek-r1-0528` | R1-class open reasoner |
| `google/gemini-2.5-flash-lite` | Flash + reasoning + MM-capable |
| `openai/gpt-4.1-mini` | Classic cheap chat (no reasoning API; Jun 2024 cutoff) |
| `meta-llama/llama-4-scout` | Open instruct + MM-capable |
| `google/gemma-4-31b-it:free` | Free reasoner + MM-capable (rate limits) |

### Scoring (analyze)

`python harness.py analyze ...` re-scores runs against on-disk gold
(`expected.jsonl` preferred). For `same_referent_as_input` (suggest) it uses
a deterministic cascade: normalized equality → aliases → Levenshtein ≥ 0.85.
Reports **lenient** accuracy (any `allowed[]` entry; primary heatmaps) and
**strict** accuracy (first / preferred entry), plus `validation_tiers.csv`.
Acceptance with a value not in scope is `hallucinated_scope`; treating a
scope surface-variant as suggest is `wrong_state`.

## Adding a new experiment

1. Create `llm_cleaner/experiments/expNN_<name>.py` with a top-level
   `def run(ctx: RunContext) -> None:` that calls `run_matrix` or
   `run_batch_matrix`.
2. Add the name to `EXPERIMENT_NAMES` in `llm_cleaner/experiments/__init__.py`.

That's it.

## Adding a new test case

Create a folder under one of the data roots with:

```
large_tests/<scenario>/<case>/
    scope.csv          # one column, header optional
    input_data.csv     # column 'raw_value'
    expected.jsonl     # predicate gold (preferred)
                       # or expected.csv: expected_state, expected_value, notes
```

Prefer regenerating via `python generate_data.py`. Then re-run
`python harness.py seed` (it upserts, so duplicates are safe).

If the parent folder name is not in `SCENARIO_FROM_FOLDER` in
`llm_cleaner/seed.py`, add it.

## Database schema

`test_cases` holds one row per (folder, raw_value); `runs` holds one row
per LLM call. See `db/init/01_schema.sql`. The view `runs_summary`
gives quick per-experiment aggregates:

```sql
SELECT * FROM runs_summary WHERE experiment_name = 'exp01_core_matrix';
```

## OpenRouter feature matrix

Per the plan §9, everything goes through the standard
`POST /api/v1/chat/completions` endpoint already used in the original
script. The harness:
- attempts `response_format: json_schema` for P3, falls back to
  `json_object`, falls back to text+parse;
- captures `usage.cost`, `usage.prompt_tokens`, `usage.completion_tokens`;
- captures the actual `provider` (which physical host served the call)
  for the threats-to-validity section;
- passes `seed` through for deterministic-mode comparisons in
  `exp04_variance`.

Each call records which `response_format_used` it ended up with in the
`runs` table so model-by-model schema support can be reported.

## Cost ballpark (hard cap ~$100)

Prices from live OpenRouter `/api/v1/models` (prompt/completion $/1M),
assuming ~900 input tokens and ~150 output (chat) / ~700 (reasoners) per call.
`deepseek-r1-0528` dominates cost (~$0.002/call); gemma free is $0.

| Plan | Calls (approx) | Blended est. | Worst (all as R1) |
|------|----------------|--------------|-------------------|
| Large `exp01`, 6 models × **1 rep** (default) | ~37k | **~$19** | ~$78 |
| Smoke (`--limit` / `--suite small` 3-rep alias) | depends on limit | low | — |
| Large `exp01`, 6 models × 3 reps (opt-in `--repetitions 3`) | ~111k | ~$57 | ~$235 |

**Recommended thesis budget under $100:**

```powershell
# Default: large suite, 1 rep on exp01 (~$19)
python harness.py run --experiment exp01_core_matrix
python harness.py run --experiment exp02_prompt_ablation
# ... exp03..exp08

# Cheap pass when iterating
python harness.py run --experiment exp01_core_matrix --limit 50
```

Expected total for the large default path depends on which follow-on
experiments you run; `exp01` alone is **~$19** blended. Stay under
**$100** by keeping the large-suite 1-rep default. Do **not** pass
`--repetitions 3` on the full large suite unless you have budget left —
that is the ~$235 worst-case path. Use `--limit N` for dev;
`--repetitions N` overrides the suite default.

## One-off folder smoke

```powershell
python script.py large_tests/accept_with_renaming/colors
```

Uses the OpenRouter client without touching the database.
