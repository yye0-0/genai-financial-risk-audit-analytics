import sqlite3

from streamlit.testing.v1 import AppTest

from src.config import PATHS


def test_clean_clone_to_demo_and_all_dashboard_views(tmp_path, monkeypatch):
    monkeypatch.setenv("RISK_EXPERIMENT_DIR", str(tmp_path))
    app = AppTest.from_file(str(PATHS.root / "app.py"), default_timeout=60).run()
    assert not app.exception and not app.error
    app.button(key="module_experiments").click().run()
    app.main.button[0].click().run()
    assert not app.exception and not app.error
    for page in ("效果看板", "分层分析", "成本与 ROI", "迭代建议"):
        app.radio(key="experiment_page").set_value(page).run()
        assert not app.exception and not app.error
        if page == "效果看板":
            for view in ("策略回测", "Agent 对照"):
                app.main.radio[1].set_value(view).run()
                assert not app.error and not app.exception
        if page == "成本与 ROI":
            app.number_input[0].set_value(0.0).run()
            assert not app.exception


def test_human_workspace_first_submission_and_refresh(tmp_path, monkeypatch):
    monkeypatch.setenv("RISK_EXPERIMENT_DIR", str(tmp_path))
    app = AppTest.from_file(str(PATHS.root / "app.py"), default_timeout=20).run()
    app.button(key="go_experiments").click().run()
    app.radio(key="experiment_page").set_value("审核工作台").run()
    app.main.selectbox[0].select("真人 A/B · 规则辅助").run()
    app.main.selectbox[1].select("R02").run()

    def click(label):
        next(w for w in app.button if w.label == label).click().run()
        assert not app.exception and not app.error

    for _ in range(2):
        click("打开案例并开始计时")
        app.run()
        click("查看原始证据")
        if any(w.label == "查看辅助建议" for w in app.button):
            click("查看辅助建议")
            click("将建议填入备注")
        app.main.radio[1].set_value("review").run()
        if len(app.main.selectbox) > 2:
            app.main.selectbox[-1].select("证据不足").run()
        app.text_area[0].input("Checked source evidence").run()
        click("提交并进入下一题")
    with sqlite3.connect(tmp_path / "human_ab_offline.sqlite3") as db:
        assert db.execute("SELECT COUNT(*) FROM review_outcomes").fetchone()[0] == 2
        assert db.execute("SELECT COUNT(*) FROM experiment_exposure").fetchone()[0] == 2
        assert db.execute("SELECT COUNT(*) FROM review_events WHERE event='assist'").fetchone()[0] == 1
    app.radio(key="experiment_page").set_value("效果看板").run()
    app.main.selectbox[0].select("真人 A/B · 规则辅助").run()
    assert not app.error and not app.exception and len(app.metric) == 0
