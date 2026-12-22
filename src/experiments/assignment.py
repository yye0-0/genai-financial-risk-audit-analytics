"""Constrained randomization. Each 2x2 block has a single independent coin."""
from __future__ import annotations

import random
from dataclasses import dataclass

from .cases import Scenario


@dataclass(frozen=True)
class Assignment:
    reviewer: str
    case_id: str
    block_id: int
    arm: str
    position: int


def assign(cases: list[Scenario], seed: int) -> list[Assignment]:
    if len(cases) != 40 or len({c.key for c in cases}) != 40:
        raise ValueError("Expected 40 different pilot cases")
    rng = random.Random(seed)
    reviewers = [f"R{i:02}" for i in range(1, 9)]
    rng.shuffle(reviewers)
    ordered = sorted(cases, key=lambda c: (c.complexity, c.risk, c.kind, rng.random()))
    pairs = list(zip(ordered[::2], ordered[1::2]))
    rng.shuffle(pairs)
    tasks = {r: [] for r in reviewers}
    block = 0
    for i, pair in enumerate(pairs):
        # Each pair of cases goes to two disjoint reviewer pairs. Five balanced cycles.
        for team in (i % 4, (i + 1) % 4):
            coin = rng.randrange(2)
            for j, reviewer in enumerate(reviewers[team * 2:team * 2 + 2]):
                for k, case in enumerate(pair):
                    tasks[reviewer].append((case.key, block, "AB"[coin ^ j ^ k]))
            block += 1
    result = []
    for reviewer, items in tasks.items():
        rng.shuffle(items)
        result.extend(Assignment(reviewer, *item, pos) for pos, item in enumerate(items, 1))
    return result
