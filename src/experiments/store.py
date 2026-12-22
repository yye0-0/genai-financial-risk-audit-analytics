"""One SQLite file per immutable protocol. The stream of review outcomes is append-only."""
from __future__ import annotations

from contextlib import contextmanager
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import sqlite3
import time

import pandas as pd

from ..config import PATHS
from .assignment import assign
from .cases import ACTIONS, scenarios

SQL = PATHS.root / "sql"
QUERIES = ("balance", "funnel", "metrics", "segments", "overrides", "daily", "cost", "roi")


@contextmanager
def database(path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    db = sqlite3.connect(path, timeout=15)
    db.row_factory = sqlite3.Row
    try:
        db.executescript((SQL / "schema.sql").read_text(encoding="utf-8"))
        yield db
        db.commit()
    except BaseException:
        db.rollback()
        raise
    finally:
        db.close()


def query(db, name, **params):
    if name not in QUERIES:
        raise ValueError("Unknown analysis")
    return pd.read_sql_query((SQL / f"{name}.sql").read_text(encoding="utf-8"), db, params=params)


def save_metric(db, name, value):
    db.execute("INSERT OR REPLACE INTO experiment_metrics VALUES(?,?,?)",
               (name, json.dumps(value, ensure_ascii=False, allow_nan=False), time.time()))


def protocol(db, experiment, source, cfg, fingerprint=""):
    design = json.dumps({"version": 1, "config": asdict(cfg), "fingerprint": fingerprint}, sort_keys=True)
    db.execute("INSERT OR IGNORE INTO experiment_config VALUES(1,?,?,?,?)",
               (experiment, source, design, time.time()))
    existing = db.execute("SELECT experiment,source,design FROM experiment_config").fetchone()
    if tuple(existing) != (experiment, source, design):
        raise ValueError("This database belongs to a different protocol. Use a separate output directory.")


def init_pilot(db, cfg, source="human", aa=False, *, assistance_id="offline_rules"):
    if source not in ("human", "simulation"):
        raise ValueError("Invalid source")
    seed = cfg.seed + int(aa)
    pool = {s.key: s for s in scenarios(seed) if s.split == "pilot"}
    tasks = assign(list(pool.values()), seed)
    fingerprint = hashlib.sha256(json.dumps([asdict(s) for s in pool.values()],
                                            sort_keys=True).encode()).hexdigest()
    protocol(db, "AA" if aa else "AB", source, cfg, fingerprint + ":" + assistance_id)
    expected = []
    for t in tasks:
        s = pool[t.case_id]
        expected.append((t.reviewer, t.case_id, t.block_id, t.arm, t.position,
                         int(not aa and t.arm == "B"), s.risk, s.kind, s.amount, s.complexity, s.target))
    if not db.execute("SELECT 1 FROM experiment_assignment LIMIT 1").fetchone():
        db.executemany("INSERT INTO experiment_assignment VALUES(NULL,?,?,?,?,?,?,?,?,?,?,?)", expected)
    actual = db.execute("SELECT * FROM experiment_assignment ORDER BY id").fetchall()
    if [tuple(row)[1:] for row in actual] != expected:
        raise ValueError("Assignment integrity check failed")
    db.commit()
    return pool


def next_task(db, reviewer):
    return db.execute("""SELECT id,case_id,position,assisted FROM review_facts
                         WHERE reviewer=? AND submitted IS NULL ORDER BY position LIMIT 1""",
                      (reviewer,)).fetchone()


def record(db, task_id, event, now=None):
    if event not in ("open", "evidence", "assist", "edit", "submit"):
        raise ValueError("Invalid event")
    at = time.time() if now is None else now
    if event == "open":
        db.execute("INSERT OR IGNORE INTO experiment_exposure VALUES(?,?)", (task_id, at))
    task = db.execute("SELECT * FROM review_facts WHERE id=?", (task_id,)).fetchone()
    if (task is None or task["opened"] is None or task["submitted"] is not None
            or at < task["opened"] or event in ("assist", "edit") and not task["assisted"]
            or event == "assist" and not task["evidence"] or event == "edit" and not task["viewed"]):
        raise ValueError("Invalid review event or task already submitted")
    db.execute("INSERT OR IGNORE INTO review_events(assignment_id,event,event_time) VALUES(?,?,?)",
               (task_id, event, at))
    return task


def submit(db, task_id, action, notes, cfg, *, suggestion=None, reason=None, draft=None, now=None):
    at = time.time() if now is None else now
    if action not in ACTIONS or not notes.strip():
        raise ValueError("Decision and review notes required")
    with db:
        row = record(db, task_id, "submit", at)
        if not row["evidence"]:
            raise ValueError("Read evidence before submitting")
        if row["viewed"] and (suggestion not in ACTIONS or not draft):
            raise ValueError("Missing displayed recommendation")
        if not row["viewed"] and suggestion is not None:
            raise ValueError("Unseen recommendation")
        if suggestion is not None and action != suggestion and not (reason or "").strip():
            raise ValueError("Explain any change to the recommendation")
        edited = int(notes.strip() != draft.strip()) if suggestion is not None else None
        if edited:
            record(db, task_id, "edit", at)
        seconds = at - row["opened"]
        db.execute("INSERT INTO review_outcomes VALUES(?,?,?,?,?,?,?,?,?)",
                   (task_id, at, seconds, int(seconds >= cfg.timeout_seconds), action, notes.strip(),
                    suggestion, reason if suggestion != action and suggestion else None, edited))
        db.execute("DELETE FROM experiment_metrics")


def log_agent(db, row, evidence, calls):
    key = (row["case_id"], row["strategy"])
    db.execute("INSERT INTO agent_results VALUES(?,?,?,?)",
               (*key, row["split"], json.dumps(row, allow_nan=False)))
    db.executemany("INSERT INTO agent_tool_logs VALUES(?,?,?,?,?,?)",
                   [(*key, i, e.tool_name, e.status, e.evidence_id) for i, e in enumerate(evidence, 1)])
    db.executemany("INSERT INTO llm_usage_logs VALUES(?,?,?,?,?,?,?,?,?)",
                   [(*key, i, c["model"], c["status"], c["ms"], c["input_tokens"],
                     c["output_tokens"], c["cost"]) for i, c in enumerate(calls, 1)])
