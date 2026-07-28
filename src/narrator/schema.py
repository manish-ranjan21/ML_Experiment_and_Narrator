from datetime import datetime
from typing import Literal

from pydantic import BaseModel, field_validator


class NarrativeReport(BaseModel):
    winning_model: str
    key_metric: str
    key_metric_value: float
    confidence: Literal["high", "moderate", "too_close_to_call"]
    summary: str
    tradeoffs: list[str]
    recommendations: list[str]
    prompt_version: str
    generated_at: datetime

    @field_validator("summary")
    @classmethod
    def summary_length(cls, v: str) -> str:
        words = v.split()
        if len(words) > 200:
            raise ValueError(f"Summary too long: {len(words)} words, max 200")
        return v

    @field_validator("recommendations")
    @classmethod
    def at_least_one(cls, v: list[str]) -> list[str]:
        if len(v) < 1:
            raise ValueError("Must have at least one recommendation")
        return v
