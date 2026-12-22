"""Local runner. Live requests are opt-in, bounded and cached per case and strategy."""
from __future__ import annotations

from dataclasses import asdict
import hashlib
import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile

import pandas as pd

from ..llm import get_provider
from . import DEMO
from .benchmark import Decision, evaluate, routing, summarize
from .cases import scenarios
from .pilot import analyse, simulate
from .recommendations import replay_next
from .replay import replay
from .roi import assumptions
from .store import QUERIES, database, log_agent, protocol, query, save_metric

STRATEGIES = ("single_shot", "fixed_workflow", "bounded_agent")


def export(out: Path, name, data):
    out.mkdir(parents=True, exist_ok=True)
    dest = out / name
    payload = json.dumps(data, ensure_ascii=False, allow_nan=False, indent=2)
    with NamedTemporaryFile(mode="w", dir=out, delete=False, encoding="utf-8") as temp:
        temp.write(payload)
    Path(temp.name).replace(dest)


def run_policy(out, cfg, path=DEMO):
    result = replay(path, cfg)
    result.update(assumptions=asdict(cfg), next=replay_next(result))
    export(out, "replay.json", result)
    return result


def run_simulation(out, cfg, mixed=False):
    results = {}
    for aa, name in ((True, "aa"), (False, "ab")):
        with database(out / f"simulation_{name}.sqlite3") as db:
            simulate(db, cfg, aa)
            result = analyse(db, cfg, mixed=mixed)
            results[name] = result
            for q in QUERIES:
                if q == "cost" or (aa and q == "roi"):
                    continue
                table = query(db, q, **(assumptions(cfg) if q == "roi" else {}))
                table.to_csv(out / f"{name}_{q}.csv", index=False, encoding="utf-8-sig")
    export(out, "simulation.json", results)
    return results


def run_benchmark(out, cfg, mode="offline", limit=100):
    if not 1 <= limit <= 100 or mode not in ("offline", "openai", "ollama"):
        raise ValueError("Select a supported provider and 1–100 cases")
    if mode == "openai" and not all(os.getenv(k) for k in ("OPENAI_BASE_URL", "OPENAI_API_KEY", "LLM_MODEL")):
        raise ValueError("Set OPENAI_API_KEY, OPENAI_BASE_URL and LLM_MODEL in your local .env")
    adapter = None if mode == "offline" else get_provider(mode)
    model = adapter.model if adapter else "offline_rules"
    pool = scenarios(cfg.seed)
    # Changing model, cases, endpoint or protocol must not silently reuse old observations.
    identity = [model, os.getenv("OPENAI_BASE_URL") if mode == "openai" else mode,
                [asdict(s) for s in pool], "report-v1"]
    fingerprint = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()
    rows = []
    with database(out / f"agent_{mode}.sqlite3") as db:
        protocol(db, "agent", mode, cfg, fingerprint)
        db.commit()
        for case in pool[:limit]:
            for strategy in STRATEGIES:
                cached = db.execute("SELECT payload FROM agent_results WHERE case_id=? AND strategy=?",
                                    (case.key, strategy)).fetchone()
                if cached:
                    rows.append(json.loads(cached["payload"]))
                    continue
                row, evidence, calls = evaluate(case, strategy, cfg, adapter)
                log_agent(db, row, evidence, calls)
                db.commit()
                rows.append(row)
                if adapter and len(rows) >= 3 and all(r["error"] for r in rows[-3:]):
                    raise RuntimeError("Three consecutive provider or schema errors. Check model and logs.")
        frame = pd.DataFrame(rows)
        result = dict(source=mode, model=model, cases=limit, fingerprint=fingerprint,
                      summary=summarize(frame), routing=routing(frame, pool) if limit == 100 else None)
        save_metric(db, "benchmark", result)
        # SQL audit covers the entire cached run, even during a limited preview.
        scoped = query(db, "cost")
        scoped.to_csv(out / f"agent_{mode}_cost_all_cached.csv", index=False)
        frame.drop(columns="suggestion").to_csv(out / f"agent_{mode}.csv", index=False)
    export(out, f"agent_{mode}.json", result)
    return result


def cached_assistance(out, cfg, mode, cases):
    """Read-only import. No model call on page load. No evaluation labels in the UI."""
    path = out / f"agent_{mode}.sqlite3"
    if mode not in ("ollama", "openai") or not path.exists():
        raise ValueError("请先运行对应模型的离线预生成命令，至少覆盖前 40 个试验案例。")
    with database(path) as db:
        meta = db.execute("SELECT * FROM experiment_config").fetchone()
        if not meta or meta["source"] != mode or json.loads(meta["design"])["config"] != asdict(cfg):
            raise ValueError("模型评测配置与试验不一致。")
        rows = db.execute("""SELECT case_id,payload FROM agent_results
                             WHERE split='pilot' AND strategy='bounded_agent'""").fetchall()
    reports = {r["case_id"]: json.loads(r["payload"])["suggestion"] for r in rows}
    if set(reports) != set(cases) or not all(reports.values()):
        raise ValueError("40 个案例的模型建议尚未全部通过结构及引用校验，请检查评测结果。")
    key = hashlib.sha256(json.dumps([meta["design"], reports], sort_keys=True).encode()).hexdigest()
    return key, {k: Decision.model_validate(v) for k, v in reports.items()}


def demo(out, cfg, mixed=False):
    existing = out / "replay.json"
    if existing.is_file() and json.loads(existing.read_text(encoding="utf-8"))["file"] != DEMO.name:
        raise ValueError("Keep the custom replay. Run demo with a different --output directory.")
    result = dict(policy=run_policy(out, cfg), review=run_simulation(out, cfg, mixed),
                  agent=run_benchmark(out, cfg))
    return result
