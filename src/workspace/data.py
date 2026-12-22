"""Read model artifacts independently from the optional row-level review queue."""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from ..config import PATHS
from ..rag import retrieve_for_flags
from ..risk_engine import assess_transaction

PAYSIM_SHA = "16910f90577b0d981bf8ff289714510bb89bc71bff7d3f220f024e287e4eea6b"
SNAPSHOT = "随附案例"
LOCAL = "本地评分队列"
DEMO = "演示训练队列"


def read_json(path: Path, default=None):
    return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else default


def sources(root: Path):
    """Prefer an existing user's queue. Never make the full download a launch requirement."""
    available = {}
    for label, path, queue in ((LOCAL, root, "scored_transactions.csv"),
                               (SNAPSHOT, root, "eval_cases.json"),
                               (DEMO, root / "demo", "scored_transactions.csv")):
        if (path / queue).is_file() and (path / "model_metrics.json").is_file():
            available[label] = Dataset(label, path)
    return available


def mask(value):
    value = str(value)
    return value[:1] + "***" + value[-4:] if len(value) > 5 else "***"


def safe_transaction(row):
    fields = {key: row[key] for key in ("step", "type", "amount", "oldbalanceOrg", "oldbalanceDest")
              if key in row}
    fields.update({k: mask(row[k]) for k in ("nameOrig", "nameDest") if k in row})
    return fields


@dataclass(frozen=True)
class Dataset:
    label: str
    path: Path

    @property
    def metrics(self):
        return read_json(self.path / "model_metrics.json")

    @property
    def description(self):
        if self.label == SNAPSHOT:
            return "分层评测样本 · 保存的风险分数"
        if self.label == DEMO:
            return "合成演示交易 · 本地训练"
        return "本地模型输出 · 保留的测试队列"

    @property
    def audit_db(self):
        # Keep existing case IDs and database for users who already ran the original pipeline.
        name = "sample_audit.sqlite3" if self.label == SNAPSHOT else "case_audit.sqlite3"
        return self.path / name

    def queue(self):
        if self.label != SNAPSHOT:
            frame = pd.read_csv(self.path / "scored_transactions.csv")
            frame["case_id"] = [f"CASE-{i:06d}" for i in frame.index]
            return frame
        rows = []
        for item in read_json(self.path / "eval_cases.json"):
            signals = item["assessment"]["model_signals"]
            rows.append({**item["transaction"], "case_id": item["case_id"],
                         "champion_score": signals["calibrated_model_score"],
                         "anomaly_score": signals["anomaly_score"],
                         "predicted_alert": int(any(f["code"] == "RF_MODEL_ALERT"
                                                    for f in item["assessment"]["red_flags"])),
                         "isFraud": int(item["metadata"]["dataset_label"])})
        return pd.DataFrame(rows)

    def case(self, row):
        if self.label == SNAPSHOT:
            # Preserve original assessments even if a rounded score is near the threshold.
            snapshot = next(c for c in read_json(self.path / "eval_cases.json")
                            if c["case_id"] == row["case_id"])
            assessment = snapshot["assessment"]
            policies = snapshot["retrieved_policies"]
        else:
            metrics = self.metrics
            thresholds = metrics["validation"]
            assessment = assess_transaction(
                row, float(row["champion_score"]), float(row["anomaly_score"]),
                thresholds["isolation_forest"]["threshold"],
                thresholds[metrics["champion"]]["threshold"]).to_dict()
            policies = retrieve_for_flags([flag["policy_id"] for flag in assessment["red_flags"]])
        return {"case_id": row["case_id"], "transaction": safe_transaction(row),
                "assessment": assessment, "retrieved_policies": policies}


def bundled_cases():
    return read_json(PATHS.root / "data" / "investigation_cases.json", [])
