"""Fictional alerts. Scenario truth is stored outside the model input."""
from __future__ import annotations

import random
from dataclasses import dataclass

from ..investigation import TOOL_NAMES

CONTEXT, HISTORY, PROFILE, NETWORK, POLICY = TOOL_NAMES
ACTIONS = ("clear", "review", "escalate")
POLICY_TEXT = (
    "先看交易、历史和规则。转账或提现需查对手方。高风险、历史金额倍数 ≥3、新对手 ≥3、"
    "对手方一天内来源账户 ≥5 或有历史预警时，还需查对手和网络。"
    "必要资料缺失、拒绝访问或互相冲突时转复核。快速分流或同时有至少 2 次预警和至少 5 个来源时升级。"
    "其余证据充分且无异常时可建议解除预警，最终由人工决定。"
)


@dataclass(frozen=True)
class Scenario:
    case: dict
    split: str
    category: str
    target: str
    required: tuple[str, ...]
    unavailable: tuple[str, ...]
    complexity: str

    @property
    def key(self):
        return self.case["case_id"]

    @property
    def risk(self):
        return self.case["assessment"]["risk_label"]

    @property
    def amount(self):
        return self.case["transaction"]["amount"]

    @property
    def kind(self):
        return self.case["transaction"]["type"]


def scenarios(seed: int) -> list[Scenario]:
    rng = random.Random(seed)
    # Independent shuffled identifiers and stratified 40 / 20 / 40 partitions.
    counts = {"high": 6, "benign": 4, "network": 5, "incomplete": 3, "fault": 2}
    ids = rng.sample(range(100000, 1000000), 100)
    rows = []
    for split, factor in (("pilot", 2), ("development", 1), ("holdout", 2)):
        types = [t for t, n in counts.items() for _ in range(n * factor)]
        rng.shuffle(types)
        for index, category in enumerate(types):
            key = f"CASE-{ids.pop()}"
            high = category == "high"
            network = category == "network"
            benign = category == "benign"
            incomplete = category in {"incomplete", "fault"}
            risk = ("HIGH" if high else rng.choice(["LOW", "MEDIUM", "HIGH"]) if benign
                    else rng.choice(["MEDIUM", "HIGH"]))
            kind = rng.choice(["TRANSFER", "CASH_OUT", "PAYMENT"])
            if incomplete:
                kind = rng.choice(["TRANSFER", "CASH_OUT"])
            unusual = high or incomplete or (network and (kind == "PAYMENT" or rng.random() < .5))
            amount = rng.randint(100, 82000) if rng.random() < .55 else rng.randint(82001, 490000)
            tx = {"type": kind, "step": rng.randint(1, 743), "amount": amount,
                  "oldbalanceOrg": amount + rng.randint(0, 90000)}
            score = {"HIGH": 76, "MEDIUM": 48, "LOW": 22}[risk] + rng.randint(-8, 8)
            history = {"amount_vs_baseline_ratio": round(rng.uniform(3.3, 10) if unusual
                                                         else rng.uniform(.3, 2.8), 1),
                       "new_counterparties": rng.randint(3, 9) if unusual else rng.randint(0, 2)}
            profile = {"inbound_accounts_24h": rng.randint(5, 15) if network or high else rng.randint(1, 4),
                       "previous_alerts": rng.randint(2, 5) if high else 0}
            graph = {"rapid_fan_out_detected": network or (high and rng.random() < .35)}
            context = {"account_history": history, "counterparty_profile": profile,
                       "network_snapshot": graph}
            required = [CONTEXT, HISTORY, POLICY]
            complex_case = risk == "HIGH" or unusual or network
            if kind != "PAYMENT" or complex_case:
                required.append(PROFILE)
            if complex_case:
                required.append(NETWORK)
            unavailable, errors = [], {}
            if category == "fault":
                context.pop("network_snapshot")
                unavailable.append(NETWORK)
                errors["network_snapshot"] = rng.choice(["permission_denied", "timeout"])
            if category == "incomplete":
                if index % 2:
                    context.pop("counterparty_profile")
                    unavailable.append(PROFILE)
                else:
                    history["verified_inbound_accounts_24h"] = profile["inbound_accounts_24h"] + 5
            case = {"case_id": key, "transaction": tx,
                    "assessment": {"risk_label": risk, "risk_score": score,
                                   "red_flags": [{"code": "RF_MODEL_ALERT"}] if risk == "HIGH" else []},
                    "retrieved_policies": [{"id": "SIM-01", "text": POLICY_TEXT}],
                    "investigation_context": context, "tool_errors": errors}
            target = "escalate" if high or network else "review" if incomplete else "clear"
            rows.append(Scenario(case, split, category, target, tuple(required), tuple(unavailable),
                                 "complex" if complex_case else "simple"))
    return rows
