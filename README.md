# Autonomous Experimenter + Narrator

An end-to-end ML pipeline that autonomously trains, evaluates, and selects the best classifier — then generates a human-readable narrative report by sending only structured metrics to an LLM. Designed to demonstrate how production ML systems can combine deterministic experimentation with controlled, schema-validated LLM augmentation.

## The Idea

In real-world ML teams, two bottlenecks recur:

1. **Experiment tracking is messy.** Data scientists run notebooks, tweak hyperparameters, and compare results manually. Reproducibility is an afterthought.
2. **Communicating results to stakeholders is slow.** Translating metrics into business-language recommendations requires context-switching from technical to non-technical framing.

This project solves both in a single, config-driven pipeline:

- **Stage 1 (Experimenter):** A deterministic, reproducible runner that trains N models from a YAML spec, computes consistent metrics, selects a winner by explicit rule, and serializes everything as schema-validated JSON.
- **Stage 2 (Narrator):** A controlled LLM integration that consumes only aggregated metrics (never raw data), produces a schema-validated JSON conclusion with confidence levels, tradeoff analysis, and actionable recommendations — with retry logic and a deterministic template fallback if the LLM misbehaves.

The key insight: **the LLM is a presentation layer, not a decision-maker.** Model selection is deterministic; the LLM's job is synthesis and communication.

## Architecture

```
┌─────────────────────────────────────────────────────────────────────┐
│                         config/experiment.yaml                       │
│            (models, hyperparams, dataset, selection metric)          │
└──────────────────────────────────┬──────────────────────────────────┘
                                   │
                                   ▼
┌─────────────────────────────────────────────────────────────────────┐
│                       STAGE 1: EXPERIMENTER                          │
│                                                                      │
│  ┌──────────┐    ┌──────────────┐    ┌────────────────────────┐     │
│  │  Data     │───▶│  Train N     │───▶│  Compute Metrics       │     │
│  │  Loader   │    │  Models      │    │  (acc/prec/rec/f1/auc) │     │
│  └──────────┘    └──────────────┘    └───────────┬────────────┘     │
│                                                   │                  │
│                                      ┌────────────▼────────────┐    │
│                                      │  Select Winner by Rule  │    │
│                                      │  (max selection_metric)  │    │
│                                      └────────────┬────────────┘    │
│                                                   │                  │
└───────────────────────────────────────────────────┼──────────────────┘
                                                    │
                                    ExperimentRun JSON (schema-validated)
                                                    │
                                                    ▼
┌─────────────────────────────────────────────────────────────────────┐
│                        STAGE 2: NARRATOR                             │
│                                                                      │
│  ┌──────────────┐    ┌─────────────────┐    ┌──────────────────┐   │
│  │  Jinja2       │───▶│  Claude API      │───▶│  Pydantic        │   │
│  │  Prompt       │    │  (metrics only)  │    │  Validation      │   │
│  │  Template     │    └─────────────────┘    └────────┬─────────┘   │
│  └──────────────┘                                     │             │
│                                                       │             │
│                              ┌─────────────────────────┤            │
│                              │                         │             │
│                        Pass? ▼                   Fail? ▼             │
│                   ┌──────────────┐         ┌───────────────────┐    │
│                   │  Cache +      │         │  Retry (N times)  │    │
│                   │  Return       │         │  or Fallback      │    │
│                   └──────────────┘         └───────────────────┘    │
│                                                                      │
└─────────────────────────────────────────────────────────────────────┘
                                    │
                                    ▼
                    NarrativeReport (JSON + Markdown)
```

## Approach: End-to-End Walkthrough

### 1. Configuration-Driven Experimentation

Everything starts from `config/experiment.yaml`:

```yaml
dataset: data/telco_churn.csv
target_column: Churn
test_size: 0.2
random_seed: 42
selection_metric: f1

models:
  - name: logistic_regression
    estimator: sklearn.linear_model.LogisticRegression
    params: {max_iter: 1000, random_state: 42}
  - name: random_forest
    estimator: sklearn.ensemble.RandomForestClassifier
    params: {n_estimators: 200, random_state: 42}
  - name: gradient_boosting
    estimator: sklearn.ensemble.GradientBoostingClassifier
    params: {n_estimators: 100, random_state: 42}
```

Adding a new model means adding a YAML block — no code changes required. The registry dynamically imports any scikit-learn estimator by its dotted path.

### 2. Data Loading with Integrity Guarantees

The data loader (`src/data/loader.py`):
- Reads the CSV and computes a SHA-256 hash of the dataframe (reproducibility fingerprint)
- Auto-encodes categorical features via LabelEncoder
- Performs stratified train/test split (preserving class distribution)
- Returns a Pydantic-validated `LoadedDataset` object

The data hash is logged with every run — if someone modifies the CSV, the hash changes and you know results aren't comparable.

### 3. Fault-Isolated Model Training

The runner (`src/experimenter/runner.py`) iterates over configured models with per-model try/except:

- A failing model (bad import, convergence error, OOM) gets status `"failed"` with the error message captured
- Other models continue unaffected
- Winner selection considers only successful models
- Every run gets a unique ID (`run_{uuid}`) and timestamps

This matters in production: you don't want a flaky experimental model to crash your entire pipeline at 3 AM.

### 4. Consistent Metric Computation

All models are evaluated identically (`src/experimenter/metrics.py`):
- Accuracy, Precision, Recall, F1 (binary, zero_division=0)
- ROC-AUC (when `predict_proba` is available)
- Training wall-clock time

The winner is selected by a single rule: `max(selection_metric)` across successful models. No subjective judgment, no ambiguity.

### 5. Schema-Validated Serialization

The `ExperimentRun` Pydantic model ensures every run has:
- `run_id`, `timestamp`, `dataset_hash`, `config_hash`
- Full `ModelResult` list with metrics + status
- Explicit `winner` field

This JSON becomes the single source of truth — consumed by the narrator, stored for audit.

### 6. LLM Narrator with Guardrails

The narrator (`src/narrator/client.py`) is where LLM integration gets interesting:

**What goes to the LLM:**
- Aggregated metrics JSON only — never raw data, never PII, never training samples

**Prompt engineering:**
- Versioned Jinja2 templates (`prompts/v1_conclusion.md.j2`)
- Explicit output schema in the prompt
- Confidence rules baked into the prompt (within 2% → "too_close_to_call", within 5% → "moderate")
- Role framing: "data science analyst reporting to a non-technical stakeholder"

**Output validation:**
- Response parsed as JSON, validated against `NarrativeReport` Pydantic schema
- Summary capped at 200 words (enforced by validator)
- Must have at least 1 recommendation
- Confidence must be one of three valid literals

**Failure handling:**
- Strip markdown fences if LLM wraps response in ```json blocks
- Retry with error feedback ("Your previous response failed validation: {error}. Fix and retry.")
- After N retries, fall back to a deterministic template that uses the metrics directly
- Cache successful responses (keyed on metrics + prompt version) to avoid redundant API calls

**Provider flexibility:**
- Supports both direct Anthropic API (`ANTHROPIC_API_KEY`) and AWS Bedrock (IAM-based)
- Model configurable via `config/narrator.yaml`

### 7. Report Generation

The pipeline produces two outputs:
- **JSON report** — machine-readable, for downstream systems or dashboards
- **Markdown report** — human-readable, with winner, confidence level, summary, tradeoffs, and recommendations

Example output from a real run:

> **Winner: logistic_regression** (F1: 0.7080, Confidence: HIGH)
>
> "Logistic regression significantly outperforms the other models with an F1 score of 0.71, compared to 0.58 for the next best option. It trains nearly 15x faster than random forest, making it both more accurate and efficient."

## Design Decisions and Why They Matter

| Decision | Rationale |
|----------|-----------|
| No raw data touches the LLM | Privacy, cost, and focus — the LLM shouldn't re-derive metrics |
| Schema-validated LLM output | LLMs hallucinate structure; Pydantic catches malformed responses before they propagate |
| Retry + fallback | The pipeline must always produce output, even if the LLM API is down |
| Prompt versioning | Enables A/B testing prompts without code changes |
| Config-driven models | Adding/removing models is a YAML edit, not a code change |
| Fault isolation per model | One bad model shouldn't void an entire experiment batch |
| Deterministic winner selection | The LLM narrates the decision; it doesn't make it |
| Data + config hashing | Reproducibility — you can always verify whether two runs are comparable |
| Caching narrator output | Same metrics + same prompt = same report; avoid redundant API spend |

## Tech Stack

- **Python 3.11+** — type hints, modern syntax
- **scikit-learn** — model training and evaluation
- **pandas** — data loading and preprocessing
- **Pydantic v2** — schema validation throughout the pipeline
- **Anthropic SDK** — Claude API integration (with Bedrock fallback)
- **Jinja2** — prompt templating with versioning
- **structlog** — structured, JSON-friendly logging
- **PyYAML** — configuration management
- **pytest** — unit and integration tests
- **ruff** — linting
- **Docker + docker-compose** — containerized execution with MLflow tracking
- **GitHub Actions** — CI (lint + test on every push/PR)

## Quick Start

```bash
# Install
pip install -e ".[dev]"

# Run the full pipeline
export ANTHROPIC_API_KEY=sk-...
python -m src.pipeline config/experiment.yaml

# Or with Docker
docker-compose up

# Run tests
pytest tests/ -v

# Lint
ruff check src/ tests/
```

## Project Structure

```
autonomous-experimenter/
├── config/
│   ├── experiment.yaml          # Model definitions, dataset, selection metric
│   └── narrator.yaml            # LLM model, prompt version, retry config
├── src/
│   ├── pipeline.py              # Orchestrator: experiment → narrate → report
│   ├── data/
│   │   ├── loader.py            # CSV loading, encoding, stratified split
│   │   └── schema.py            # DatasetConfig, LoadedDataset (Pydantic)
│   ├── experimenter/
│   │   ├── runner.py            # Main experiment loop (train, evaluate, select)
│   │   ├── registry.py          # Dynamic sklearn estimator resolution
│   │   ├── metrics.py           # Metric computation + ExperimentRun schema
│   │   └── tracker.py           # Run serialization to disk
│   └── narrator/
│       ├── client.py            # LLM call with retry, validation, cache, fallback
│       ├── schema.py            # NarrativeReport Pydantic model
│       └── prompts/
│           └── v1_conclusion.md.j2  # Versioned prompt template
├── tests/
│   ├── test_runner.py           # End-to-end experiment tests
│   ├── test_metrics.py          # Metric computation tests
│   └── test_narrator_schema.py  # Schema validation tests
├── results/
│   ├── experiment_runs/         # Raw ExperimentRun JSONs
│   └── reports/                 # Generated narrative reports (JSON + MD)
├── data/
│   └── telco_churn.csv          # Kaggle Telco Customer Churn dataset
├── Dockerfile
├── docker-compose.yml           # Pipeline + MLflow tracking server
├── pyproject.toml
└── .github/workflows/ci.yml     # Lint + test on push/PR
```

## Environment Variables

| Variable | Required | Purpose |
|----------|----------|---------|
| `ANTHROPIC_API_KEY` | Yes (or use Bedrock) | Direct Anthropic API access |
| `AWS_REGION` | No (default: us-east-1) | For AnthropicBedrock provider |
| `MLFLOW_TRACKING_URI` | No | MLflow server for experiment tracking |
