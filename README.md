# Autonomous Experimenter + Narrator

A two-stage ML pipeline: an experimenter trains and evaluates multiple classifiers against a config-driven spec, logging reproducible, schema-validated results; a narrator consumes those structured metrics and returns a schema-validated JSON conclusion with a confidence flag and concrete recommendations.

## Quick Start

```bash
pip install -e ".[dev]"

# Download the Telco Churn dataset to data/telco_churn.csv
# https://www.kaggle.com/datasets/blastchar/telco-customer-churn

# Run the full pipeline
python -m src.pipeline config/experiment.yaml

# Run tests
pytest tests/ -v
```

## Architecture

```
config/experiment.yaml → Experimenter → ExperimentRun JSON → Narrator → NarrativeReport
```

- **Experimenter** (`src/experimenter/`): trains models defined in YAML config, evaluates with consistent metrics, picks a winner by explicit rule, logs everything.
- **Narrator** (`src/narrator/`): sends only structured metrics to Claude, validates output against a pydantic schema, retries on failure, falls back to template if LLM fails.

## Configuration

- `config/experiment.yaml` — models, hyperparams, selection metric
- `config/narrator.yaml` — prompt version, model, confidence threshold

## Design Decisions

- No raw data touches the LLM — only aggregated metrics
- Schema-validated LLM output with retry + fallback
- One bad model doesn't crash the batch (fault isolation)
- Every run is reproducible (fixed seeds, config/data hashes)
- Prompt versioning via filename convention

## Environment Variables

- `ANTHROPIC_API_KEY` — required for the narrator component
