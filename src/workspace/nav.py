"""Visible navigation shared by every workspace, including the experiments lab."""
from __future__ import annotations

from pathlib import Path

import streamlit as st

from .data import Dataset

PAGES = {
    "home": "项目首页",
    "overview": "风控总览",
    "cases": "案例调查",
    "agent": "Agent 与政策",
    "audit": "审计记录",
    "governance": "模型与 LLM 治理",
    "experiments": "A/B 实验平台",
    "guide": "使用指南",
}
REPO = "https://github.com/yye0-0/genai-financial-risk-audit-analytics"


def go(page, *, source=None, case_id=None):
    st.session_state.page = page
    if source:
        st.session_state.source = source
    if case_id:
        st.session_state.open_case = case_id
    st.query_params["page"] = page


def jump(page, label, key, primary=False, **kwargs):
    st.button(label, key=key, type="primary" if primary else "secondary",
              on_click=go, args=(page,), kwargs=kwargs, use_container_width=True)


def sidebar(options: dict[str, Dataset]):
    if "page" not in st.session_state:
        requested = st.query_params.get("page", "home")
        st.session_state.page = requested if requested in PAGES else "home"
    page = st.session_state.page
    if st.session_state.get("source") not in options:
        st.session_state.source = next(iter(options), None)
    with st.sidebar:
        st.markdown("""<div class="identity"><span class="logo">RA</span>
                     <div>Risk &amp; Audit<small>FINANCIAL ANALYTICS</small></div></div>""",
                    unsafe_allow_html=True)
        for code, name in PAGES.items():
            if code == "home":
                st.caption("工作区")
            if code == "governance":
                st.caption("评估与帮助")
            jump(code, name, "go_" + code, primary=page == code)
        if options:
            # Use a distinct widget key. The chosen source persists even while the selector is hidden.
            if page in ("home", "overview", "cases", "audit", "governance"):
                choices = list(options)
                st.selectbox("数据来源", choices, index=choices.index(st.session_state.source),
                             key="data_picker", on_change=_change_source)
        st.markdown(f"[GitHub 仓库 ↗]({REPO})")
    return page, options.get(st.session_state.source)


def _change_source():
    st.session_state.source = st.session_state.data_picker
    st.session_state.pop("open_case", None)


def theme():
    st.markdown("<style>" + Path(__file__).with_name("style.css").read_text(encoding="utf-8")
                + "</style>", unsafe_allow_html=True)


def heading(title, subtitle):
    st.title(title)
    st.caption(subtitle)


def show_table(frame):
    st.dataframe(frame, hide_index=True, use_container_width=True)
