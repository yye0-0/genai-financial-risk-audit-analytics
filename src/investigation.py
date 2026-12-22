"""Bounded, evidence-first investigation workflows.

The module intentionally separates control flow from model prose.  Tools are
read-only projections of case data; an LLM may choose from their names through
an adapter in a later deployment, but it never receives database credentials or
arbitrary SQL/Cypher execution rights.
"""
from __future__ import annotations

from copy import deepcopy
from dataclasses import asdict, dataclass
from time import perf_counter
from typing import Callable, Literal

ToolName = Literal[
    "get_case_context", "get_account_history", "get_counterparty_profile",
    "get_network_snapshot", "get_policy_requirements",
]

TOOL_NAMES: tuple[ToolName, ...] = (
    "get_case_context", "get_account_history", "get_counterparty_profile",
    "get_network_snapshot", "get_policy_requirements",
)


@dataclass(frozen=True)
class ToolEvidence:
    evidence_id: str
    tool_name: ToolName
    status: Literal["available", "unavailable"]
    source_paths: list[str]
    payload: dict

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass(frozen=True)
class InvestigationRun:
    strategy: Literal["fixed_workflow", "bounded_agent"]
    evidence: list[ToolEvidence]
    tool_calls: list[ToolName]
    stopped_reason: str
    latency_ms: float

    def to_dict(self) -> dict:
        return {
            "strategy": self.strategy,
            "evidence": [item.to_dict() for item in self.evidence],
            "tool_calls": self.tool_calls,
            "stopped_reason": self.stopped_reason,
            "latency_ms": self.latency_ms,
        }


def _context(case: dict) -> dict:
    """Optional normalized enrichment supplied by an approved data adapter."""
    return case.get("investigation_context", {})


def _available(tool_name: ToolName, case: dict, source_key: str, source_paths: list[str]) -> ToolEvidence:
    data = _context(case).get(source_key)
    if data is None and source_key in case.get("tool_errors", {}):
        return ToolEvidence(f"{case['case_id']}:{tool_name}:unavailable", tool_name,
                            "unavailable", [], {"reason": case["tool_errors"][source_key]})
    if data is None:
        return ToolEvidence(
            evidence_id=f"{case['case_id']}:{tool_name}:unavailable",
            tool_name=tool_name,
            status="unavailable",
            source_paths=[],
            payload={"reason": f"{source_key} was not supplied for this case"},
        )
    return ToolEvidence(
        evidence_id=f"{case['case_id']}:{tool_name}", tool_name=tool_name,
        status="available", source_paths=source_paths, payload=data,
    )


def get_case_context(case: dict) -> ToolEvidence:
    return ToolEvidence(
        evidence_id=f"{case['case_id']}:get_case_context", tool_name="get_case_context",
        status="available",
        source_paths=["transaction", "assessment", "retrieved_policies"],
        payload={
            "transaction": case["transaction"],
            "assessment": case["assessment"],
            "policy_ids": [item["id"] for item in case.get("retrieved_policies", [])],
        },
    )


def get_account_history(case: dict) -> ToolEvidence:
    return _available("get_account_history", case, "account_history", ["investigation_context.account_history"])


def get_counterparty_profile(case: dict) -> ToolEvidence:
    return _available("get_counterparty_profile", case, "counterparty_profile", ["investigation_context.counterparty_profile"])


def get_network_snapshot(case: dict) -> ToolEvidence:
    return _available("get_network_snapshot", case, "network_snapshot", ["investigation_context.network_snapshot"])


def get_policy_requirements(case: dict) -> ToolEvidence:
    return ToolEvidence(
        evidence_id=f"{case['case_id']}:get_policy_requirements",
        tool_name="get_policy_requirements", status="available",
        source_paths=["retrieved_policies"],
        payload={"policies": case.get("retrieved_policies", [])},
    )


TOOLS: dict[ToolName, Callable[[dict], ToolEvidence]] = {
    "get_case_context": get_case_context,
    "get_account_history": get_account_history,
    "get_counterparty_profile": get_counterparty_profile,
    "get_network_snapshot": get_network_snapshot,
    "get_policy_requirements": get_policy_requirements,
}

# The callable boundary lets a live LLM planner be injected without giving the
# core workflow access to model credentials or removing its safety controls.
Planner = Callable[[dict, list[ToolName]], ToolName | None]


def heuristic_next_tool(case: dict, called: list[ToolName]) -> ToolName | None:
    """Deterministic offline planner used for tests and reproducible demonstrations.

    A production planner can replace this function only with a typed allow-listed
    decision.  The workflow guard still enforces the call limit and tool set.
    """
    if not called:
        return "get_case_context"
    # Investigate behavioural history before relationship data.
    if "get_account_history" not in called:
        return "get_account_history"
    observed = {item["tool_name"]: item["payload"] for item in case.get("observations", [])}
    history = observed.get("get_account_history", {})
    unusual = history.get("amount_vs_baseline_ratio", 0) >= 3 or history.get("new_counterparties", 0) >= 3
    transfer_like = case["transaction"].get("type") in {"TRANSFER", "CASH_OUT"} or unusual
    high_priority = case["assessment"].get("risk_label") in {"HIGH", "CRITICAL"}
    if (transfer_like or high_priority) and "get_counterparty_profile" not in called:
        return "get_counterparty_profile"
    profile = observed.get("get_counterparty_profile", {})
    inspect_network = (high_priority or unusual or profile.get("inbound_accounts_24h", 0) >= 5
                       or profile.get("previous_alerts", 0) > 0)
    if inspect_network and "get_network_snapshot" not in called:
        return "get_network_snapshot"
    if "get_policy_requirements" not in called:
        return "get_policy_requirements"
    return None


def run_investigation(case: dict, strategy: Literal["fixed_workflow", "bounded_agent"] = "bounded_agent",
                      max_steps: int = 5, planner: Planner | None = None,
                      on_result: Callable[[ToolEvidence], None] | None = None) -> InvestigationRun:
    """Run an auditable read-only investigation with a hard tool-call budget."""
    if max_steps < 1:
        raise ValueError("max_steps must be at least one")
    started = perf_counter()
    calls: list[ToolName] = []
    evidence: list[ToolEvidence] = []
    if strategy not in ("fixed_workflow", "bounded_agent"):
        raise ValueError(f"Unsupported strategy: {strategy}")
    max_steps = min(max_steps, len(TOOL_NAMES))
    inputs = planner_inputs(case)
    safe_case = {**case, **inputs}
    for index in range(max_steps):
        if strategy == "fixed_workflow":
            tool_name = TOOL_NAMES[index]
        else:
            visible = {**deepcopy(inputs), "observations": [item.to_dict() for item in evidence]}
            tool_name = (planner or heuristic_next_tool)(visible, calls.copy())
            if tool_name is None:
                break
        if tool_name not in TOOLS:
            raise ValueError(f"Planner returned a non-allow-listed tool: {tool_name}")
        if tool_name in calls:
            raise ValueError(f"Planner attempted a repeated tool call: {tool_name}")
        calls.append(tool_name)
        evidence.append(TOOLS[tool_name](safe_case))
        if on_result:
            on_result(evidence[-1])

    stopped = "tool_budget_reached" if len(calls) >= max_steps else "evidence_plan_complete"
    return InvestigationRun(strategy, evidence, calls, stopped, (perf_counter() - started) * 1000)


def planner_inputs(case: dict) -> dict:
    return {"case_id": case["case_id"],
            "transaction": {k: v for k, v in case["transaction"].items()
                            if k in ("step", "type", "amount", "oldbalanceOrg", "oldbalanceDest")},
            "assessment": {k: v for k, v in case["assessment"].items()
                           if k in ("risk_label", "risk_score", "red_flags")}}


def attach_investigation(case: dict, run: InvestigationRun) -> dict:
    """Return a copy that can safely be supplied to a narrative model."""
    return {**{k: case[k] for k in ("case_id", "transaction", "assessment", "retrieved_policies")},
            "investigation_evidence": [item.to_dict() for item in run.evidence],
            "investigation_trace": {"strategy": run.strategy, "tool_calls": run.tool_calls,
                                    "stopped_reason": run.stopped_reason}}
