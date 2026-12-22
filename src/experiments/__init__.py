"""Capacity replay, crossed review pilot and evidence benchmark."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import yaml

from ..config import PATHS

OUTPUT = PATHS.artifacts / "experiments"
DEMO = PATHS.raw / "demo_paysim.csv"


@dataclass(frozen=True)
class Settings:
    seed: int
    replicates: int
    capacity: float
    prevention: float
    review_cost: float
    false_alarm_cost: float
    alpha: float
    power: float
    baseline_seconds: float
    block_sd_seconds: float
    target_reduction: float
    accuracy_margin: float
    unsafe_limit: float
    timeout_seconds: int
    monthly_cases: int
    hourly_rate: float
    assistance_cost: float
    qa_cost: float
    monthly_fixed: float
    input_per_million: float | None
    output_per_million: float | None

    def __post_init__(self):
        for v in (self.alpha, self.power, self.capacity, self.target_reduction,
                  self.accuracy_margin, self.unsafe_limit):
            if not 0 < v < 1:
                raise ValueError("Rates must be between zero and one")
        if self.replicates < 500 or not 0 <= self.prevention <= 1:
            raise ValueError("Invalid bootstrap count or prevention assumption")
        if min(self.baseline_seconds, self.block_sd_seconds, self.timeout_seconds,
               self.monthly_cases) <= 0 or any(v is not None and v < 0 for v in vars(self).values()):
            raise ValueError("Invalid design assumptions")


def settings(path: Path = PATHS.root / "config" / "experiments.yaml") -> Settings:
    return Settings(**yaml.safe_load(path.read_text(encoding="utf-8")))
