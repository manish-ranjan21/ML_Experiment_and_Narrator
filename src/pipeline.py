import sys
from pathlib import Path

import structlog

from src.experimenter.runner import run_experiment
from src.experimenter.tracker import save_run
from src.narrator.client import narrate

structlog.configure(
    processors=[
        structlog.processors.TimeStamper(fmt="iso"),
        structlog.processors.add_log_level,
        structlog.dev.ConsoleRenderer(),
    ]
)
logger = structlog.get_logger()


def render_report_markdown(report) -> str:
    confidence_emoji = {"high": "HIGH", "moderate": "MODERATE", "too_close_to_call": "INCONCLUSIVE"}
    lines = [
        f"# Experiment Report",
        f"",
        f"**Generated:** {report.generated_at}",
        f"**Prompt version:** {report.prompt_version}",
        f"**Confidence:** {confidence_emoji.get(report.confidence, report.confidence)}",
        f"",
        f"## Winner: {report.winning_model}",
        f"",
        f"**{report.key_metric}:** {report.key_metric_value:.4f}",
        f"",
        f"## Summary",
        f"",
        report.summary,
        f"",
        f"## Tradeoffs",
        f"",
    ]
    for t in report.tradeoffs:
        lines.append(f"- {t}")
    lines += [
        f"",
        f"## Recommendations",
        f"",
    ]
    for r in report.recommendations:
        lines.append(f"- {r}")
    return "\n".join(lines)


def main():
    config_path = sys.argv[1] if len(sys.argv) > 1 else "config/experiment.yaml"

    logger.info("pipeline.start", config=config_path)

    run = run_experiment(config_path)
    run_path = save_run(run, "results/experiment_runs/")
    logger.info("pipeline.experiment_saved", path=str(run_path))

    report = narrate(run)
    report_md = render_report_markdown(report)

    reports_dir = Path("results/reports")
    reports_dir.mkdir(parents=True, exist_ok=True)
    report_path = reports_dir / f"{run.run_id}_report.md"
    report_path.write_text(report_md)

    report_json_path = reports_dir / f"{run.run_id}_report.json"
    report_json_path.write_text(report.model_dump_json(indent=2))

    logger.info("pipeline.done", report=str(report_path), winner=report.winning_model)
    print(f"\n{'='*60}")
    print(report_md)
    print(f"{'='*60}")


if __name__ == "__main__":
    main()
