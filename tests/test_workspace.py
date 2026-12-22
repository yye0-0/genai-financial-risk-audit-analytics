"""Check the first-visit workflow without an API, raw PaySim or a trained bundle."""
import json
import shutil
import sqlite3
from dataclasses import replace

import pytest
from streamlit.testing.v1 import AppTest

from src.config import PATHS
from src.workspace.data import DEMO, LOCAL, SNAPSHOT, sources
from src.workspace.nav import PAGES


@pytest.fixture
def workspace(tmp_path, monkeypatch):
    from src import config

    folder = tmp_path / "artifacts"
    folder.mkdir()
    for name in ("model_metrics.json", "model_comparison.csv", "feature_importance.csv",
                 "llm_eval_summary.csv", "llm_eval_manifest.json", "retrieval_metrics.json", "eval_cases.json"):
        shutil.copy(PATHS.artifacts / name, folder / name)
    monkeypatch.setattr(config, "PATHS", replace(PATHS, artifacts=folder))
    monkeypatch.setenv("RISK_EXPERIMENT_DIR", str(tmp_path / "experiment"))
    monkeypatch.setenv("LLM_PROVIDER", "openai")
    return folder


def launch():
    return AppTest.from_file(str(PATHS.root / "app.py"), default_timeout=30).run()


def click(app, key):
    app.button(key=key).click().run()
    assert not app.exception and not app.error


def click_label(app, label):
    next(w for w in app.main.button if w.label == label).click().run()
    assert not app.exception and not app.error


def test_project_first_and_every_module_reachable(workspace):
    app = launch()
    assert app.session_state.page == "home"
    assert set(b.label for b in app.sidebar.button) == set(PAGES.values())
    assert app.sidebar.selectbox[0].value == SNAPSHOT
    assert not app.exception and not app.error
    for key in ("overview", "cases", "agent", "audit", "governance", "experiments"):
        click(app, "module_" + key)
        assert app.session_state.page == key
        if key == "overview":
            assert len(app.metric) == 8
            initial = app.metric[4].value
            app.select_slider[0].set_value("top_0.010").run()
            assert app.metric[4].value != initial
        if key == "agent":
            app.main.selectbox[0].select("AML-DEMO-002").run()
            assert [len(t.value) for t in app.dataframe[:2]] == [3, 5]
            app.text_input[0].input("POL-002").run()
            assert any("Balance depletion" in m.value for m in app.markdown)
        click(app, "go_home")
    click(app, "home_guide")
    assert app.title.values == ["使用指南"] and len(app.code) >= 5
    assert not list(workspace.glob("*.sqlite3"))


def test_offline_brief_audit_and_reopen_without_losing_case(workspace, monkeypatch):
    from src import llm

    monkeypatch.setattr(llm, "OpenAICompatibleLLM", lambda **kw: pytest.fail("Unrequested API call"))
    app = launch()
    click(app, "start_case")
    assert "False negatives" not in app.main.radio[0].options
    selected = app.main.selectbox[0].value
    click_label(app, "Generate analyst brief")
    assert any("offline_mock" in m.value for m in app.success)
    app.text_area[0].input("Verified policy").run()
    click_label(app, "Save disposition")
    assert any("offline_mock" in m.value for m in app.success)
    assert not (workspace / "case_audit.sqlite3").exists()
    with sqlite3.connect(workspace / "sample_audit.sqlite3") as db:
        assert db.execute("SELECT case_id FROM audit_events").fetchall() == [(selected,)]
    click(app, "case_to_audit")
    assert app.main.selectbox[0].value == selected
    click(app, "reopen_case")
    assert app.main.selectbox[0].value == selected
    assert app.text_area[0].value == "Verified policy"
    app.toggle[0].set_value(True).run()
    app.main.radio[0].set_value("False negatives").run()
    assert app.main.selectbox[0].value != selected
    assert not any("offline_mock" in m.value for m in app.success)
    app.toggle[0].set_value(False).run()
    assert app.main.radio[0].value == "Model alerts" and not app.exception


def test_selected_case_has_no_hidden_answers_or_raw_accounts(workspace):
    snapshot = sources(workspace)[SNAPSHOT]
    records = json.loads((workspace / "eval_cases.json").read_text())
    frame = snapshot.queue()
    assert len(frame) == len(records)
    for row in frame.to_dict("records")[:4]:
        case = snapshot.case(row)
        assert set(case) == {"case_id", "assessment", "transaction", "retrieved_policies"}
        assert "isFraud" not in case["transaction"] and "newbalanceOrig" not in case["transaction"]
        assert row["nameOrig"] not in json.dumps(case) and row["nameDest"] not in json.dumps(case)


def test_scored_and_sample_queues_are_independent(workspace):
    snapshot = sources(workspace)[SNAPSHOT]
    scored = snapshot.queue().drop(columns=["case_id"]).head(5)
    scored.to_csv(workspace / "scored_transactions.csv", index=False)
    demo = workspace / "demo"
    demo.mkdir()
    for filename in ("scored_transactions.csv", "model_metrics.json"):
        shutil.copy(workspace / filename, demo / filename)
    choices = sources(workspace)
    assert list(choices) == [LOCAL, SNAPSHOT, DEMO]
    assert len({s.audit_db for s in choices.values()}) == 3
    app = launch()
    assert app.sidebar.selectbox[0].value == LOCAL
    click(app, "start_case")
    assert app.main.selectbox[0].value.startswith("CASE-")
    click_label(app, "Save disposition")
    assert (workspace / "case_audit.sqlite3").exists()
    for label in [SNAPSHOT, DEMO]:
        app.sidebar.selectbox[0].select(label).run()
        assert not app.exception and app.session_state.source == label
        click(app, "go_audit")
        assert app.button(key="audit_start")
        click(app, "go_cases")


def test_without_any_queue_guide_and_agent_are_accessible(workspace):
    (workspace / "eval_cases.json").unlink()
    app = launch()
    click(app, "module_cases")
    click(app, "no_queue_guide")
    click(app, "go_agent")
    assert app.title.values == ["Agent 与政策"]
