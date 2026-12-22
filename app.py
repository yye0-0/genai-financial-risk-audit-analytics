"""Financial risk and audit workspace. Run with python -m streamlit run app.py."""
from __future__ import annotations

import streamlit as st

from src.config import PATHS
from src.workspace.data import sources
from src.workspace.home import guide, home
from src.workspace.nav import jump, sidebar, theme


def main():
    st.set_page_config(page_title="GenAI Financial Risk & Audit Analytics", layout="wide")
    theme()
    page, source = sidebar(sources(PATHS.artifacts))
    if page == "home":
        home(source)
    elif page == "guide":
        guide(source)
    elif page == "experiments":
        from src.experiments.ui import render

        render()
    elif page == "agent":
        from src.workspace.agent import agent_page

        agent_page()
    elif page in ("overview", "governance"):
        from src.workspace.portfolio import governance, portfolio

        (portfolio if page == "overview" else governance)(source)
    elif source is None:
        st.info("本地还没有可用队列。可先用 Agent 示例体验取证，或按使用指南生成演示队列。")
        jump("agent", "查看 Agent 取证", "no_queue_agent")
        jump("guide", "打开使用指南", "no_queue_guide")
    else:
        from src.workspace.cases import audit, investigation

        (investigation if page == "cases" else audit)(source)


if __name__ == "__main__":
    main()

