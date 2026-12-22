"""Simulation and human pilots share the same state machine, never the same database."""
from __future__ import annotations

import random

import pandas as pd

from .benchmark import rules
from .cases import ACTIONS
from .guardrails import checks, verdict
from .metrics import diagnostics
from .power_analysis import plan
from .recommendations import review_next
from .roi import assumptions, estimate
from .segmentation import contrasts
from .statistics import effects, mixed_sensitivity
from .store import init_pilot, query, record, save_metric, submit
from ..investigation import run_investigation

LABELS = {"clear": "解除预警", "review": "补充复核", "escalate": "升级调查"}


def assistance(scenario, decision=None):
    if decision is None:
        decision = rules(run_investigation(scenario.case).evidence)
    details = [f"建议{LABELS[decision.action]}。"]
    labels = {"amount": "交易金额", "amount_vs_baseline_ratio": "相对历史倍数",
              "inbound_accounts_24h": "24 小时来源账户数", "previous_alerts": "历史预警",
              "rapid_fan_out_detected": "快速分流"}
    for path, value in decision.claims.items():
        field = path.split(".")[-1]
        if field in labels:
            details.append(f"{labels[field]} {value}")
    if decision.missing:
        details.append("资料不可用 " + ", ".join(decision.missing))
    if decision.conflict:
        details.append("历史与对手方资料冲突")
    return decision.action, " · ".join(details)


def simulate(db, cfg, aa=False):
    pool = init_pilot(db, cfg, "simulation", aa)
    rng = random.Random(cfg.seed + int(aa))
    reviewer_effect = {i: rng.gauss(0, 22) for i in range(1, 9)}
    for task in db.execute("SELECT * FROM review_facts ORDER BY id").fetchall():
        s = pool[task["case_id"]]
        reviewer = int(task["reviewer"][1:])
        start = 1767225600 + (task["position"] - 1) * 1800 + reviewer * 30
        # A/A consumes identical distributions across arms. Never import simulated values into human runs.
        viewed = task["assisted"] and rng.random() < .90
        complex_case = s.complexity == "complex"
        duration = (cfg.baseline_seconds + reviewer_effect[reviewer] + (25 if complex_case else -25)
                    + rng.gauss(0, cfg.block_sd_seconds) - task["position"] * .5)
        if viewed:
            duration = duration * (.76 if complex_case else .97) + 3
        duration = round(max(32, duration), 2)
        correct = rng.random() < (.92 if viewed else .90)
        action = s.target if correct else rng.choice([a for a in ACTIONS if a != s.target])
        suggestion, draft = assistance(s) if viewed else (None, None)
        notes = draft if viewed and action == suggestion and rng.random() < .6 else "模拟审核备注"
        if task["submitted"] is not None:
            continue
        i = task["id"]
        record(db, i, "open", start)
        record(db, i, "evidence", start + 5)
        if viewed:
            record(db, i, "assist", start + 9)
        submit(db, i, action, notes, cfg, suggestion=suggestion, draft=draft,
               reason="模拟分歧", now=start + duration)


def analyse(db, cfg, mixed=False):
    info = db.execute("SELECT * FROM experiment_config").fetchone()
    source, aa = info["source"], info["experiment"] == "AA"
    frame = pd.read_sql_query("SELECT * FROM review_facts", db)
    gates = checks(frame, cfg)
    result = dict(source=source, experiment=info["experiment"], gates=gates, planning=plan(cfg))
    complete = gates["complete"] and gates["balanced"]
    delta = effects(frame, cfg) if complete else None
    result["decision"] = verdict(gates, delta, source, aa, cfg)
    if complete:
        result["effects"] = delta
        result["diagnostics"] = diagnostics(frame)
        if mixed:
            result["mixed"] = mixed_sensitivity(frame)
        metrics = query(db, "metrics").set_index("arm")
        if not aa:
            result["economics"] = estimate(*metrics.loc[["A", "B"], "mean_seconds"], **assumptions(cfg))
            result["next"] = review_next(contrasts(query(db, "segments")), cfg)
    save_metric(db, "review", result)
    return result
