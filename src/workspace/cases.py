"""Investigate a saved sample or a scored queue without exposing evaluation labels."""
from __future__ import annotations

import json
import os
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

from ..audit_store import ALLOWED_STATUSES, get_case, list_events, recent_cases, save_disposition
from ..explainability import local_sensitivity
from ..investigation import attach_investigation, run_investigation
from ..llm import generate_narrative, get_provider
from .agent import trace
from .data import SNAPSHOT, mask
from .nav import heading, jump, show_table

PROVIDERS = {"mock": "Offline contract mock", "openai": "OpenAI-compatible API", "ollama": "Local Ollama"}


@st.cache_resource
def load_model_bundle(path: Path, modified_ns: int):
    """Only load locally trained bundles on explicit request. Refresh after retraining."""
    return joblib.load(path)


def choose_case(source):
    df = source.queue()
    st.caption(f"{source.label} · {source.description} · {len(df):,} cases")
    if df.empty:
        st.info("当前队列为空。请切换数据来源或参阅使用指南。")
        return None
    requested = st.session_state.pop("open_case", None)
    queue_key, choose_key = f"queue_{source.label}", f"select_{source.label}"
    if requested in set(df.case_id):
        st.session_state[queue_key] = "All retained test cases"
        st.session_state[choose_key] = requested
    evaluation = st.toggle("Evaluation mode (reveals offline labels)", value=False, key=f"eval_{source.label}")
    choices = ["Model alerts", "All retained test cases"]
    if evaluation:
        choices.append("False negatives")
    if st.session_state.get(queue_key) not in choices:
        st.session_state[queue_key] = choices[0]
    name = st.radio("Queue", choices, horizontal=True, key=queue_key)
    if name == "Model alerts":
        df = df.loc[df.predicted_alert == 1]
    elif name == "False negatives":
        df = df.loc[(df.predicted_alert == 0) & (df.isFraud == 1)]
    if df.empty:
        st.info("此筛选下没有案例，请换一个队列。")
        return None
    df = df.sort_values("champion_score", ascending=False, kind="stable").set_index("case_id")
    if st.session_state.get(choose_key) not in df.index:
        st.session_state.pop(choose_key, None)
    selected = st.selectbox("Alert to investigate", df.index.tolist(), key=choose_key,
                            format_func=lambda i: f"{i}   ·   {df.at[i, 'type']}   ·   {df.at[i, 'amount']:,.2f}")
    with st.expander(f"Alert queue · {len(df):,} cases"):
        shown = df[["step", "type", "amount", "nameOrig", "nameDest",
                    "champion_score", "anomaly_score", "predicted_alert"]].head(500).copy()
        for key in ("nameOrig", "nameDest"):
            shown[key] = shown[key].map(mask)
        if evaluation:
            shown["offline_label"] = df.loc[shown.index, "isFraud"]
        show_table(shown.reset_index())
        st.caption("列表最多显示前 500 笔，上方选择框可检索当前筛选下的全部案例。")
    row = {"case_id": selected, **df.loc[selected].to_dict()}
    if evaluation:
        st.info(f"Offline label · {int(row['isFraud'])}")
    return row


def signals(source, row, case, run):
    assessment = case["assessment"]
    signals = assessment["model_signals"]
    tx = case["transaction"]
    st.subheader(f"{case['case_id']}　 /　{tx['type']}　 /　`{tx['nameOrig']}` → `{tx['nameDest']}`")
    cols = st.columns(4)
    for col, (label, value) in zip(cols, [
        ("Risk level", assessment["risk_label"]), ("Priority score", f"{assessment['risk_score']} / 100"),
        ("Calibrated model score", f"{row['champion_score']:.4%}"),
        ("Anomaly signal", "Above threshold" if row["anomaly_score"] >= signals["anomaly_threshold"]
         else "Below threshold")]):
        col.metric(label, value)
    action = assessment["recommended_action"]
    st.caption(f"Suggested action · {action}　 /　优先级用于安排人工复核，不能直接证明欺诈。")
    st.markdown("**交易事实与风险信号**")
    show_table(pd.DataFrame([{"Amount": tx["amount"], "Type": tx["type"],
                              "Origin balance": tx["oldbalanceOrg"], "Simulation hour": tx["step"]}]))
    flags = assessment["red_flags"]
    if flags:
        show_table(pd.DataFrame([{"Control": f["code"], "Reason": f["description"],
                                  "Priority floor": f["score_floor"], "Policy": f["policy_id"]} for f in flags]))
    else:
        st.caption("No rule flags.")
    with st.expander("政策依据与 Agent 取证"):
        for policy in case["retrieved_policies"]:
            st.markdown(f"**{policy['id']} · {policy['title']}**")
            st.write(policy["text"])
        st.caption("当前 PaySim 数据没有账户历史、对手档案和网络关系。工具会明确标记缺失信息。")
        trace(run, inline=True)
    with st.expander("Model sensitivity explanation"):
        st.write("逐个将特征替换为训练参考值，观察分数变化。")
        model_path = source.path / "model_bundle.joblib"
        if source.label == SNAPSHOT or not model_path.exists():
            st.info("需要与当前队列配套的本地模型。运行 python run_demo.py 后，选择「演示训练队列」即可体验。")
        elif st.button("Calculate local sensitivity"):
            try:
                bundle = load_model_bundle(model_path, model_path.stat().st_mtime_ns)
                if bundle["dataset_sha256"] != source.metrics["dataset"]["sha256"]:
                    st.warning("本地模型与当前数据指纹不匹配，请重新训练。")
                else:
                    show_table(local_sensitivity(bundle, row).head(8))
            except (OSError, ValueError, KeyError, ImportError, AttributeError) as exc:
                st.warning(f"Sensitivity unavailable · {type(exc).__name__}")
    with st.expander("查看规则依据及模型阈值"):
        st.json(assessment)


def brief_panel(case, context_id):
    st.subheader("AI 调查简报")
    st.caption("默认使用离线 mock，可在设置中选择 DeepSeek 兼容接口或本地模型。简报只用于辅助人工判断。")
    with st.expander("生成设置 · Generation settings"):
        version = st.selectbox("Prompt strategy", ["grounded_structured", "few_shot",
                                                    "role_constraints", "baseline"])
        provider = st.selectbox("Provider", list(PROVIDERS), format_func=PROVIDERS.get)
    cache_key = (context_id, provider, version)
    if provider == "openai":
        st.warning("点击生成将向 .env 中配置的服务商发送脱敏交易和证据，可能产生费用。")
    if st.button("Generate analyst brief", type="primary"):
        st.session_state.pop("last_brief", None)
        if provider == "openai" and not all(os.getenv(k) for k in ("OPENAI_API_KEY", "OPENAI_BASE_URL", "LLM_MODEL")):
            st.warning("请先在 .env 中配置服务地址、模型名称和 API Key。使用指南中有示例。")
        else:
            try:
                adapter = get_provider(provider)
                raw, parsed = generate_narrative(case, version, adapter)
                if parsed is None or parsed.case_id != case["case_id"]:
                    st.error("输出结构或案例编号不符合要求，请人工复核。")
                elif (parsed.risk_label != case["assessment"]["risk_label"]
                      or set(parsed.recommended_actions) != {case["assessment"]["recommended_action"]}):
                    st.error("简报与风险引擎的标签或建议不一致，已拒绝采纳。")
                else:
                    st.session_state.last_brief = (cache_key, raw, {
                        "provider": provider, "model": getattr(adapter, "model", "offline_mock"),
                        "prompt": version, "report": parsed.model_dump()})
            except Exception as exc:
                status = getattr(exc, "status_code", None)
                if status == 402:
                    st.warning("HTTP 402 · 请检查服务商余额，或切换回离线 mock。")
                else:
                    st.error(f"生成失败 · {type(exc).__name__}。请检查配置、依赖和服务状态。")
    saved = st.session_state.get("last_brief")
    if saved and saved[0] == cache_key:
        data = saved[2]
        report = data["report"]
        st.success(f"输出已通过结构与行动一致性校验 · {data['model']}")
        st.write(report["summary"])
        with st.expander("Evidence & uncertainties"):
            for item in report["key_evidence"]:
                st.write(item["claim"])
                st.caption("Sources · " + ", ".join(item["source_paths"]))
            for item in report["uncertainties"]:
                st.write(item)
        with st.expander("Raw generated output"):
            st.code(saved[1], language="json")
        return data
    return None


def investigation(source):
    heading("案例调查", "Case investigation　 /　选择预警、核实证据、生成简报，再由人工提交处理意见。")
    row = choose_case(source)
    if row is None:
        return
    case = source.case(row)
    case_id = case["case_id"]
    run = run_investigation(case)
    signals(source, row, case, run)
    metrics = source.metrics
    sha = metrics["dataset"]["sha256"]
    version = f"{metrics['champion']}:{sha[:12]}"
    context_id = f"{source.label}:{version}:{case_id}"
    evidence = attach_investigation(case, run)
    brief = brief_panel(evidence, context_id)
    st.subheader("人工复核与审计")
    st.caption("处理结果仅保存在当前数据来源的本地数据库。请勿输入个人信息。")
    db = source.audit_db
    current = get_case(case_id, db) if db.is_file() else {"status": "NEW"}
    statuses = sorted(ALLOWED_STATUSES)
    status = st.selectbox("Case status", statuses, index=statuses.index(current["status"]),
                          key="status_" + context_id)
    notes = st.text_area("Analyst notes", current.get("analyst_notes", ""), key="notes_" + context_id)
    if st.button("Save disposition", type="primary"):
        save_disposition(case_id, status, notes, "demo_analyst", sha, version, db)
        st.success("已追加一条审核记录。")
    events = list_events(case_id, db) if db.is_file() else []
    if events:
        with st.expander(f"Audit trail · {len(events)} events"):
            event_table(events)
    report = {**evidence, "audit_events": events, "model_version": version,
              "dataset_sha256": sha, "source": source.label, "brief": brief}
    left, right = st.columns(2)
    left.download_button("Download case report", json.dumps(report, indent=2, ensure_ascii=False),
                         file_name=f"{case_id}.json", mime="application/json", use_container_width=True)
    with right:
        jump("audit", "查看审计记录", "case_to_audit")


def event_table(events):
    show_table(pd.DataFrame([{"event_id": e["event_id"], "event_time": e["event_time"],
                              "actor": e["actor"], **e["payload"]} for e in events]))


def audit(source):
    heading("审计记录", "Audit trail　 /　查询本机保存的人工处理历史，或回到原案例复核。")
    db = source.audit_db
    rows = recent_cases(db)
    st.caption(f"{source.label} · {db.name} · {len(rows)} cases")
    if not rows:
        st.info("当前数据来源还没有审核记录。在「案例调查」中点击 Save disposition 后，处理历史会出现在这里。")
        jump("cases", "调查第一笔预警", "audit_start", primary=True)
        return
    show_table(pd.DataFrame(rows))
    selected = st.selectbox("Case ID", [r["case_id"] for r in rows])
    events = list_events(selected, db)
    event_table(events)
    st.download_button("Download audit events", json.dumps(events, indent=2, ensure_ascii=False),
                       file_name=f"{selected}-events.json", mime="application/json")
    if events and events[0]["dataset_sha256"] != source.metrics["dataset"]["sha256"]:
        st.warning("记录来自另一份数据，仅提供历史事件。")
    elif selected in set(source.queue().case_id):
        jump("cases", "返回该案例 · 下载完整报告", "reopen_case", case_id=selected)
    else:
        st.caption("原案例不在当前队列中，仍可下载历史记录。")
