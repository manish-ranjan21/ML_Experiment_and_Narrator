from datetime import datetime, timezone

import pytest

from src.narrator.schema import NarrativeReport


def test_valid_report():
    report = NarrativeReport(
        winning_model="random_forest",
        key_metric="f1",
        key_metric_value=0.8723,
        confidence="high",
        summary="The random forest model outperformed alternatives on F1 score.",
        tradeoffs=["RF is slower but more accurate", "LR trains 10x faster but lower recall"],
        recommendations=["Tune RF max_depth", "Try XGBoost next"],
        prompt_version="v1",
        generated_at=datetime.now(timezone.utc),
    )
    assert report.winning_model == "random_forest"
    assert report.confidence == "high"


def test_summary_too_long():
    with pytest.raises(ValueError, match="too long"):
        NarrativeReport(
            winning_model="rf",
            key_metric="f1",
            key_metric_value=0.5,
            confidence="high",
            summary=" ".join(["word"] * 201),
            tradeoffs=["a"],
            recommendations=["b"],
            prompt_version="v1",
            generated_at=datetime.now(timezone.utc),
        )


def test_empty_recommendations():
    with pytest.raises(ValueError, match="at least one"):
        NarrativeReport(
            winning_model="rf",
            key_metric="f1",
            key_metric_value=0.5,
            confidence="moderate",
            summary="Short summary.",
            tradeoffs=["a"],
            recommendations=[],
            prompt_version="v1",
            generated_at=datetime.now(timezone.utc),
        )


def test_invalid_confidence():
    with pytest.raises(ValueError):
        NarrativeReport(
            winning_model="rf",
            key_metric="f1",
            key_metric_value=0.5,
            confidence="unknown",
            summary="Short.",
            tradeoffs=["a"],
            recommendations=["b"],
            prompt_version="v1",
            generated_at=datetime.now(timezone.utc),
        )
