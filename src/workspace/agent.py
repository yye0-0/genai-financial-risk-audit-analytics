"""Interactive inspection of the read-only workflow and its policy index."""
from __future__ import annotations

import json

import pandas as pd
import streamlit as st

from ..investigation import run_investigation
from ..rag import PolicyRetriever
from .data import bundled_cases
from .nav import heading, jump, show_table


def trace(run, *, inline=False):
    show_table(pd.DataFrame([{"step": i, "tool": e.tool_name, "status": e.status}
                             for i, e in enumerate(run.evidence, 1)]))
    st.caption(f"Tool calls {len(run.tool_calls)} / 5　 ·　 Stop reason  {run.stopped_reason}")
    evidence = [item.to_dict() for item in run.evidence]
    if inline:
        st.json(evidence, expanded=False)
    else:
        with st.expander("查看工具返回的证据"):
            st.json(evidence)


def agent_page():
    heading("Agent 与政策", "三个独立的虚构案例提供账户历史和网络线索。这里的操作不会改变交易队列。")
    workflow, lookup = st.tabs(["Agent 取证", "政策检索"])
    with workflow:
        cases = {case["case_id"]: case for case in bundled_cases()}
        if not cases:
            st.info("未找到 data/investigation_cases.json。")
        else:
            left, right = st.columns(2)
            chosen = left.selectbox("Scenario", list(cases))
            budget = right.slider("Tool budget", 1, 5, 5)
            case = cases[chosen]
            tx = case["transaction"]
            st.caption(f"{tx['type']}　 /　Amount {tx['amount']:,.2f}　 /　Risk {case['assessment']['risk_label']}")
            st.write("离线 Agent 每次读取工具结果再选下一步。固定流程按预设顺序查询。两组均限制为只读，缺失资料保留为 unavailable。")
            adaptive = run_investigation(case, max_steps=budget)
            fixed = run_investigation(case, strategy="fixed_workflow", max_steps=budget)
            a, b = st.columns(2)
            for col, run in ((a, adaptive), (b, fixed)):
                with col:
                    st.subheader(run.strategy)
                    trace(run)
            st.download_button("Download investigation trace",
                               json.dumps({"case_id": chosen, "runs": [adaptive.to_dict(), fixed.to_dict()]},
                                          indent=2), file_name=f"{chosen}-trace.json", mime="application/json")
            st.caption("试试 AML-DEMO-002，查看低风险案例如何减少不必要的工具调用。")
    with lookup:
        st.subheader("政策知识库")
        st.write("已知规则使用精确 Policy ID。按英文关键词搜索时使用本地 TF-IDF 排序。")
        query = st.text_input("Policy ID or keywords", "high value transaction")
        index = PolicyRetriever()
        query = query.strip()
        if query:
            matches = index.by_ids([query.upper()]) or index.retrieve(query)
            if not matches:
                st.info("没有匹配结果。可尝试 POL-001 或 balance depletion。")
            for result in matches:
                with st.container(border=True):
                    st.markdown(f"**{result['id']}　{result['title']}**")
                    st.write(result["text"])
                    if "retrieval_score" in result:
                        st.caption(f"Retrieval score  {result['retrieval_score']:.4f}")
        with st.expander("查看全部演示政策"):
            show_table(pd.DataFrame(index.documents))
    jump("cases", "回到案例调查", "agent_case")
