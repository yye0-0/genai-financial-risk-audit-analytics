import json
from collections import Counter
from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

from src.experiments import DEMO, settings
from src.experiments.assignment import assign
from src.experiments.benchmark import evaluate, routing
from src.experiments.cases import HISTORY, NETWORK, scenarios
from src.experiments.pilot import analyse, simulate
from src.experiments.replay import A, B, replay, top_k
from src.experiments.roi import assumptions, estimate
from src.experiments.runner import cached_assistance, run_benchmark
from src.experiments.statistics import effects, upper_bound
from src.experiments.store import database, init_pilot, next_task, query, record, submit
from src.investigation import TOOL_NAMES, heuristic_next_tool, run_investigation


@pytest.fixture
def cfg():
    return settings()


def test_allocation_paired_stratified_and_reproducible(cfg):
    pool = [s for s in scenarios(cfg.seed) if s.split == "pilot"]
    tasks = assign(pool, cfg.seed)
    assert tasks == assign(pool, cfg.seed) and tasks != assign(pool, cfg.seed + 1)
    assert len({(r.reviewer, r.case_id) for r in tasks}) == len(tasks) == 160
    assert set(Counter((r.case_id, r.arm) for r in tasks).values()) == {2}
    assert set(Counter((r.reviewer, r.arm) for r in tasks).values()) == {10}
    assert set(Counter((r.block_id, r.arm) for r in tasks).values()) == {2}
    assert set(Counter((r.block_id, r.reviewer, r.arm) for r in tasks).values()) == {1}
    assert set(Counter((r.block_id, r.case_id, r.arm) for r in tasks).values()) == {1}


def test_exposure_is_idempotent_and_missing_submissions_block_inference(tmp_path, cfg):
    path = tmp_path / "human.sqlite3"
    with database(path) as db:
        init_pilot(db, cfg)
        i = next_task(db, "R01")["id"]
        record(db, i, "open", 10)
        db.commit()
    with database(path) as db:
        init_pilot(db, cfg)
        record(db, i, "open", 18)
        db.commit()
        with pytest.raises(ValueError, match="evidence"):
            submit(db, i, "clear", "test", cfg, now=20)
        record(db, i, "evidence", 21)
        submit(db, i, "review", "uncertain", cfg, now=1010)
        assert next_task(db, "R01")["id"] != i
        with pytest.raises(ValueError):
            submit(db, i, "escalate", "late", cfg, now=1020)
        row = db.execute("SELECT * FROM review_facts WHERE id=?", (i,)).fetchone()
        assert row["seconds"] == 1000 and row["timed_out"] == 1
        assert db.execute("SELECT count(*) FROM review_events").fetchone()[0] == 3
        result = analyse(db, cfg)
        assert "effects" not in result and result["gates"]["exposure_gap"] == 1
        assert query(db, "funnel").completed.sum() == 1
        with pytest.raises(ValueError, match="different protocol"):
            init_pilot(db, cfg, "simulation")


def test_no_cross_arm_assistance_or_unexplained_override(tmp_path, cfg):
    with database(tmp_path / "human.sqlite3") as db:
        init_pilot(db, cfg)
        a, b = [db.execute("SELECT id FROM experiment_assignment WHERE arm=?", (arm,)).fetchone()[0]
                for arm in ("A", "B")]
        for i in [a, b]:
            record(db, i, "open")
            record(db, i, "evidence")
        with pytest.raises(ValueError):
            record(db, a, "assist")
        record(db, b, "assist")
        db.commit()
        with pytest.raises(ValueError, match="Explain"):
            submit(db, b, "clear", "notes", cfg, suggestion="review", draft="draft")
        submit(db, b, "clear", "notes", cfg, suggestion="review", draft="draft", reason="evidence")
        assert query(db, "overrides").overrides.sum() == 1
        assert query(db, "metrics").edit_rate.dropna().tolist() == [1]


@pytest.mark.parametrize("aa", [True, False])
def test_simulation_sql_and_metrics(tmp_path, cfg, aa):
    with database(tmp_path / "sim.sqlite3") as db:
        simulate(db, cfg, aa)
        simulate(db, cfg, aa)
        result = analyse(db, cfg)
        assert result["gates"]["balanced"] and result["gates"]["complete"]
        assert query(db, "metrics").n.tolist() == [80, 80]
        assert query(db, "daily").submissions.sum() == 160
        assert query(db, "balance").assigned.tolist() == [10] * 16
        assert query(db, "segments").n.sum() == 640
        if aa:
            assert query(db, "funnel").viewed_assistance.sum() == 0
            assert "economics" not in result
        else:
            assert "暂不推广" in result["decision"]
            assert query(db, "roi", **assumptions(cfg)).scenario_net[0] == pytest.approx(
                result["economics"]["scenario_net"])
            assert result["effects"]["seconds"]["delta"] == pytest.approx(
                query(db, "metrics").mean_seconds.diff()[1])


def test_zero_errors_are_not_proof_of_safety_and_zero_cost_roi_undefined():
    assert upper_bound(0, 22, .05) > .1 and upper_bound(0, 0, .05) is None
    assert estimate(20, 10, volume=1000, hourly=150, unit_cost=0, qa=0, fixed=0)["roi"] is None


def test_constant_block_effect(cfg):
    rows = pd.DataFrame([dict(block_id=i, arm=arm, seconds=180 if arm == "A" else 150, correct=1)
                         for i in range(40) for arm in "ABBA"])
    result = effects(rows, cfg)
    assert result["seconds"]["delta"] == -30 and result["seconds"]["p_value"] < .05
    assert result["correct"]["delta"] == 0


def test_capacity_exact_under_ties_and_empty_segments():
    s = np.ones(20)
    assert np.nonzero(top_k(s, 3))[0].tolist() == [0, 1, 2]
    groups = np.array(["OTHER"] * 20)
    assert top_k(s, 7, groups, [.9, .1, 0]).sum() == 7
    with pytest.raises(ValueError):
        top_k(s, 30)


def test_replay_untouched_chronological_test(cfg):
    result = replay(DEMO, cfg)
    train, val, test = result["splits"].values()
    assert train["step_end"] < val["step_start"] <= val["step_end"] < test["step_start"]
    assert set(r["alerts"] for r in result["metrics"].values()) == {int(test["rows"] * cfg.capacity)}
    assert result["metrics"][A]["fraud"] == result["metrics"][B]["fraud"] == test["fraud"]
    assert result["paired"]["recall"]["delta"] == pytest.approx(
        result["metrics"][B]["recall"] - result["metrics"][A]["recall"])


def test_planner_observes_only_returned_evidence_and_cannot_mutate_state(cfg):
    s = next(s for s in scenarios(cfg.seed) if s.category == "network")
    case = {**s.case, "gold": "SECRET", "investigation_gold": "SECRET"}
    case["assessment"]["recommended_action"] = "SECRET"
    case["transaction"]["isFraud"] = "SECRET"
    seen = []

    def planner(view, calls):
        assert "SECRET" not in json.dumps(view)
        assert "investigation_context" not in view
        assert [e["tool_name"] for e in view["observations"]] == calls
        seen.append(len(calls))
        view["transaction"]["amount"] = -1
        calls.append("forbidden")
        return TOOL_NAMES[len(calls) - 1]

    run = run_investigation(case, planner=planner, max_steps=99)
    assert seen == list(range(5)) and len(run.tool_calls) == 5 and s.amount > 0
    with pytest.raises(ValueError, match="repeated"):
        run_investigation(case, planner=lambda view, calls: HISTORY)


def test_observation_changes_the_route(cfg):
    case = next(s.case for s in scenarios(cfg.seed) if s.risk == "LOW")
    case["transaction"]["type"] = "PAYMENT"
    assert NETWORK not in run_investigation(case).tool_calls
    case["investigation_context"]["account_history"]["new_counterparties"] = 5
    assert NETWORK in run_investigation(case).tool_calls


def test_corpus_mix_holdout_and_abstentions(cfg):
    cases = scenarios(cfg.seed)
    assert Counter(s.category for s in cases) == {"high": 30, "network": 25, "benign": 20,
                                                  "incomplete": 15, "fault": 10}
    assert len({s.key for s in cases}) == 100
    rows = []
    for s in cases:
        for strategy in ("bounded_agent", "fixed_workflow"):
            row = evaluate(s, strategy, cfg)[0]
            if s.unavailable:
                assert row["action"] == "review" and row["tool_recall"] < 1 and row["exceptions_ok"]
            rows.append(row)
    result = routing(pd.DataFrame(rows), cases)
    assert result["eligible"] == 40 and result["paired"][0]["cases"] + result["deferred"] == 40


class Scripted:
    model = "scripted"
    last_usage = (12, 2)

    def generate(self, prompt, case):
        if "observations" in case:
            calls = [e["tool_name"] for e in case["observations"]]
            return json.dumps({"next_tool": heuristic_next_tool(case, calls), "reason": "collect evidence"})
        assert "target" not in case and "category" not in case
        return json.dumps(dict(action="clear", claims=case["facts"], missing=case["unavailable"],
                               conflict=any("verified_inbound" in k for k in case["facts"])))


def test_true_agent_action_unsafe_and_cost(cfg):
    s = next(s for s in scenarios(cfg.seed) if s.target == "escalate")
    row, evidence, calls = evaluate(s, "bounded_agent", cfg, Scripted())
    assert len(calls) == 6 and len(evidence) == 5 and row["unsafe_high"] == 1
    assert row["cost"] is None and row["input_tokens"] == 72
    row = evaluate(s, "bounded_agent", replace(cfg, input_per_million=1, output_per_million=2), Scripted())[0]
    assert row["cost"] == pytest.approx(96 / 1e6)


@pytest.mark.parametrize("response", ["bad json", '{"action":"clear","claims":{"fake":99},"missing":[],"conflict":false}'])
def test_invalid_or_invented_reports_cannot_pass(response, cfg):
    provider = Scripted()
    provider.generate = lambda *args: response
    row = evaluate(scenarios(cfg.seed)[0], "fixed_workflow", cfg, provider)[0]
    assert not row["success"] and not row["grounded"] and row["suggestion"] is None
    if response == "bad json":
        assert row["action"] == "review" and row["error"]


def test_cached_live_adapter_and_join_counts(tmp_path, cfg, monkeypatch):
    monkeypatch.setattr("src.experiments.runner.get_provider", lambda name: Scripted())
    one = run_benchmark(tmp_path, cfg, "ollama", 1)
    result = run_benchmark(tmp_path, cfg, "ollama", 40)
    assert one["cases"] == 1 and result["cases"] == 40
    pool = [s.key for s in scenarios(cfg.seed) if s.split == "pilot"]
    assert len(cached_assistance(tmp_path, cfg, "ollama", pool)[1]) == 40
    with database(tmp_path / "agent_ollama.sqlite3") as db:
        cost = query(db, "cost")
        assert int(cost.requests.sum()) == sum(r["model_calls"] for r in result["summary"])
        assert cost.model_cost.isna().all()
        assert cost.cases.sum() == 120
    assert run_benchmark(tmp_path, cfg, "ollama", 40) == result


def test_provider_balance_error_stops_immediately_without_key_disclosure(tmp_path, cfg, monkeypatch):
    attempted = []

    class BalanceError(Exception):
        status_code = 402

    class Unfunded(Scripted):
        def generate(self, prompt, case):
            attempted.append(1)
            raise BalanceError("SECRET")

    monkeypatch.setattr("src.experiments.runner.get_provider", lambda name: Unfunded())
    with pytest.raises(RuntimeError, match="HTTP 402") as error:
        run_benchmark(tmp_path, cfg, "ollama", 40)
    assert len(attempted) == 1 and "SECRET" not in str(error.value)


def test_demo_never_uses_configured_live_provider(tmp_path, cfg, monkeypatch):
    monkeypatch.setenv("LLM_PROVIDER", "openai")
    monkeypatch.setattr("src.experiments.runner.get_provider", lambda name: pytest.fail("API request"))
    result = run_benchmark(tmp_path, cfg)
    assert all(r["model_calls"] == 0 for r in result["summary"])
    assert result["routing"]["eligible"] == 40
    with pytest.raises(ValueError, match="different protocol"):
        run_benchmark(tmp_path, replace(cfg, seed=17))


def test_model_trial_cannot_switch_provider_output_midway(tmp_path, cfg):
    with database(tmp_path / "human.sqlite3") as db:
        init_pilot(db, cfg, assistance_id="snapshot-1")
        with pytest.raises(ValueError, match="different protocol"):
            init_pilot(db, cfg, assistance_id="snapshot-2")
