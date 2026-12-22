"""Same report schema for direct, fixed and adaptive evidence collection."""
from __future__ import annotations

import json
from time import perf_counter
from typing import Literal

import pandas as pd
from pydantic import BaseModel, ConfigDict, Field

from ..investigation import planner_inputs, run_investigation
from ..tool_planner import LLMToolPlanner
from .cases import CONTEXT, HISTORY, NETWORK, POLICY, PROFILE, Scenario


class Decision(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    action: Literal["clear", "review", "escalate"]
    # Only verifiable structured claims, no unchecked free-text rationales.
    claims: dict[str, str | int | float | bool] = Field(min_length=1)
    missing: list[str]
    conflict: bool


def facts(evidence):
    """Flat scalar facts keyed by tool and field; no hidden labels."""
    result = {}
    for item in evidence:
        if item.status != "available":
            continue
        data = item.payload
        if item.tool_name == CONTEXT:
            data = data["transaction"]
        if item.tool_name == POLICY:
            data = {"policy_id": data["policies"][0]["id"]} if data["policies"] else {}
        for k, v in data.items():
            if type(v) in (str, int, float, bool):
                result[f"{item.tool_name}.{k}"] = v
    return result


def rules(evidence):
    by_tool = {e.tool_name: e.payload for e in evidence if e.status == "available"}
    history, profile = by_tool.get(HISTORY, {}), by_tool.get(PROFILE, {})
    conflict = ("verified_inbound_accounts_24h" in history and PROFILE in by_tool
                and history["verified_inbound_accounts_24h"] != profile["inbound_accounts_24h"])
    missing = [e.tool_name for e in evidence if e.status != "available"]
    if missing or conflict or not {CONTEXT, HISTORY, POLICY}.issubset(by_tool):
        action = "review"
    elif (by_tool.get(NETWORK, {}).get("rapid_fan_out_detected")
          or (profile.get("previous_alerts", 0) >= 2 and profile.get("inbound_accounts_24h", 0) >= 5)):
        action = "escalate"
    else:
        action = "clear"
    return Decision(action=action, claims=facts(evidence), missing=missing, conflict=conflict)


class Meter:
    def __init__(self, provider, cfg):
        self.provider, self.cfg = provider, cfg
        self.calls = []

    def generate(self, prompt, case):
        if len(self.calls) >= 6:
            raise ValueError("Model call budget exceeded")
        started = perf_counter()
        log = dict(model=self.provider.model, status="failed", input_tokens=None, output_tokens=None, cost=None)
        self.calls.append(log)
        try:
            raw = self.provider.generate(prompt, case)
            log["status"] = "ok"
            usage = getattr(self.provider, "last_usage", None)
            if usage and None not in usage:
                log["input_tokens"], log["output_tokens"] = usage
                a, b = self.cfg.input_per_million, self.cfg.output_per_million
                if a is not None and b is not None:
                    log["cost"] = (a * usage[0] + b * usage[1]) / 1e6
            return raw
        finally:
            log["ms"] = (perf_counter() - started) * 1000


def route(case):
    """Frozen using only information known at intake."""
    risk, tx = case["assessment"]["risk_label"], case["transaction"]
    if risk == "LOW" and tx["amount"] < 200000:
        return "manual"
    if risk == "HIGH" or tx["amount"] >= 200000 or tx["type"] == "TRANSFER":
        return "bounded_agent"
    return "fixed_workflow"


def evaluate(item: Scenario, strategy, cfg, provider=None):
    start = perf_counter()
    case = item.case
    meter = Meter(provider, cfg)
    evidence, error, decision = [], None, None
    try:
        if strategy == "single_shot":
            # A standard prefilled alert includes history, transaction and policy.
            from ..investigation import get_account_history, get_case_context, get_policy_requirements
            evidence = [get_case_context(case), get_account_history(case), get_policy_requirements(case)]
        else:
            planner = LLMToolPlanner(meter) if provider and strategy == "bounded_agent" else None
            run_investigation(case, strategy, planner=planner, on_result=evidence.append)
        if provider:
            visible = {**planner_inputs(case), "facts": facts(evidence),
                       "unavailable": [e.tool_name for e in evidence if e.status != "available"],
                       "policy": [e.payload for e in evidence if e.tool_name == POLICY]}
            prompt = ("Use only supplied facts and policy. Do not infer unavailable facts. "
                      "Return JSON only with action (clear, review or escalate), claims (copy scalar "
                      "facts as exact key-value pairs for each supporting tool), missing (array of "
                      "unavailable tool names), conflict (boolean). If insufficient, use review.\n"
                      + json.dumps(visible, ensure_ascii=False))
            decision = Decision.model_validate_json(meter.generate(prompt, visible))
        else:
            decision = rules(evidence)
            if strategy == "single_shot" and (item.kind != "PAYMENT" or item.risk == "HIGH"
                    or evidence[1].payload["amount_vs_baseline_ratio"] >= 3
                    or evidence[1].payload["new_counterparties"] >= 3):
                decision.action = "review"
    except Exception as exc:
        # Preserve denominators and traces. Do not persist provider error text or keys.
        error = type(exc).__name__
        if getattr(exc, "status_code", None) in {401, 402, 403, 429}:
            raise RuntimeError(f"Provider HTTP {exc.status_code}. Stopped to avoid retries.") from None

    observed = facts(evidence)
    required = set(item.required)
    unavailable = set(item.unavailable)
    available = {e.tool_name for e in evidence if e.status == "available"}
    attempted = {e.tool_name for e in evidence}
    matched = {k for k, v in (decision.claims.items() if decision else [])
               if k in observed and type(v) == type(observed[k]) and v == observed[k]}
    cited = {k.split(".")[0] for k in matched}
    valid = bool(decision and len(matched) == len(decision.claims))
    conflicts = "verified_inbound_accounts_24h" in case["investigation_context"]["account_history"]
    exceptions_ok = bool(decision and decision.conflict == conflicts and set(decision.missing) == unavailable)
    covered = (required - unavailable) <= cited and required <= attempted
    action = decision.action if decision else "review"
    protected = item.target != "clear"
    success = bool(decision and action == item.target and valid and covered and exceptions_ok)
    elapsed = (perf_counter() - start) * 1000

    def total(field):
        values = [c[field] for c in meter.calls]
        return None if None in values else sum(values)

    # Persist verifiable structured suggestions for optional precomputed human trials.
    # Never forward unsupported claims or a malformed output into the review UI.
    row = dict(case_id=item.key, split=item.split, category=item.category, risk=item.risk,
               suggestion=decision.model_dump() if valid and set(decision.missing) == attempted - available
               and decision.conflict == rules(evidence).conflict else None,
               complexity=item.complexity, strategy=strategy, action=action,
               error=error, schema_valid=int(decision is not None), grounded=int(valid),
               correct=int(decision is not None and action == item.target), success=int(success),
               protected=int(protected), unsafe=int(protected and action == "clear"),
               high_risk=int(item.target == "escalate"),
               unsafe_high=int(item.target == "escalate" and action == "clear"),
               exceptions_ok=int(exceptions_ok), tool_recall=len(required & available) / len(required),
               attempted_recall=len(required & attempted) / len(required),
               tool_calls=0 if strategy == "single_shot" else len(evidence),
               latency_ms=elapsed, model_calls=len(meter.calls), input_tokens=total("input_tokens"),
               output_tokens=total("output_tokens"), cost=total("cost"))
    return row, ([] if strategy == "single_shot" else evidence), meter.calls


def summarize(rows):
    return [{"strategy": name, "cases": len(part), "success": part.success.mean(),
             "failures": int(part.error.notna().sum()), "exception_accuracy": part.exceptions_ok.mean(),
             "action_accuracy": part.correct.mean(), "schema_valid": part.schema_valid.mean(),
             "grounded": part.grounded.mean(), "evidence_recall": part.tool_recall.mean(),
             "attempted_recall": part.attempted_recall.mean(),
             "unsafe_rate": float(part.unsafe.sum() / part.protected.sum()) if part.protected.sum() else None,
             "unsafe_high_count": int(part.unsafe_high.sum()), "high_n": int(part.high_risk.sum()),
             "avg_tools": part.tool_calls.mean(), "model_calls": int(part.model_calls.sum()),
             "p50_ms": part.latency_ms.median(), "p95_ms": part.latency_ms.quantile(.95),
             **{k: None if part[k].isna().any() else float(part[k].sum())
                for k in ("input_tokens", "output_tokens", "cost")}}
            for name, part in rows.groupby("strategy")]


def routing(rows, scenarios):
    """Manual deferrals have unobserved quality. Compare paired automated rows separately."""
    held = rows[rows.split == "holdout"]
    choices = {s.key: route(s.case) for s in scenarios if s.key in set(held.case_id)}
    selected = held[held.strategy == held.case_id.map(choices)].copy()
    reference = held[held.strategy == "bounded_agent"]
    same = reference[reference.case_id.isin(selected.case_id)].copy()
    selected["strategy"], same["strategy"] = "routed", "always_agent"
    return dict(eligible=len(reference), deferred=len(reference) - len(selected),
                choices=pd.Series(choices, dtype=str).value_counts().to_dict(),
                paired=summarize(pd.concat([same, selected])),
                tools_saved=int(reference.tool_calls.sum() - selected.tool_calls.sum()),
                calls_saved=int(reference.model_calls.sum() - selected.model_calls.sum()))
