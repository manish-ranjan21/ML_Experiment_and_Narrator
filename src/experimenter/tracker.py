import json
from pathlib import Path

from src.experimenter.metrics import ExperimentRun


def save_run(run: ExperimentRun, output_dir: str | Path) -> Path:
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    filepath = output_dir / f"{run.run_id}.json"
    filepath.write_text(run.model_dump_json(indent=2))
    return filepath


def load_run(filepath: str | Path) -> ExperimentRun:
    data = json.loads(Path(filepath).read_text())
    return ExperimentRun(**data)
