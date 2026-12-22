"""Portfolio and governance views can render before a full scoring run."""
from __future__ import annotations

import pandas as pd
import streamlit as st

from ..agent_evaluation import evaluate_strategies
from ..config import PATHS
from .data import PAYSIM_SHA, bundled_cases, read_json
from .nav import heading, jump, show_table


def model_data(source):
    folder = source.path if source else PATHS.artifacts
    metrics = read_json(folder / "model_metrics.json")
    if not metrics:
        st.info("尚无建模结果。可在使用指南中查看训练和下载命令。")
        jump("guide", "打开使用指南", "empty_model")
        st.stop()
    label = "PaySim · 保存的模拟数据评测" if metrics["dataset"]["sha256"] == PAYSIM_SHA else "本地训练结果"
    st.caption(f"{label}　 /　Dataset SHA-256  {metrics['dataset']['sha256'][:12]}…")
    return folder, metrics


def portfolio(source):
    heading("风控总览", "Portfolio overview　 /　从完整测试窗口评估欺诈排序和审核容量。")
    folder, metrics = model_data(source)
    champion = metrics["champion"]
    test = metrics["test"][champion]
    cols = st.columns(4)
    cols[0].metric("Transactions", f"{metrics['dataset']['rows']:,}")
    cols[1].metric("Test transactions", f"{test['support']:,}")
    cols[2].metric("Test fraud prevalence", f"{test['fraud_count']/test['support']:.3%}")
    cols[3].metric("Champion PR-AUC", f"{test['average_precision']:.4f}")
    st.subheader("模型对比")
    comparison = folder / "model_comparison.csv"
    if comparison.exists():
        rows = pd.read_csv(comparison)
        rows = rows.loc[rows.split == "test"]
    else:
        rows = pd.DataFrame([{"model": name, **result} for name, result in metrics["test"].items()])
    comparison_table = rows[["model", "average_precision", "roc_auc", "precision", "recall", "f1",
                             "f2", "alert_rate", "tp", "fp", "fn"]].copy()
    comparison_table["alert_rate"] = comparison_table["alert_rate"].map(lambda v: f"{v:.4%}")
    show_table(comparison_table.round(4))
    st.caption(f"Champion · {champion}　 /　Validation budget {metrics['target_alert_rate']:.2%}　 /　"
               f"Test alert rate {test['alert_rate']:.2%}　 /　Recall at operating point {test['recall']:.2%}")
    if metrics["dataset"]["sha256"] == PAYSIM_SHA:
        st.info("PaySim 中欺诈交易常伴随余额耗尽。对比 HGB 与去除余额特征的版本，可观察模型对模拟规律的依赖。")
    st.subheader("审核容量与命中情况")
    points = test["top_k"]
    keys = list(points)
    chosen = st.select_slider("Review share", options=keys,
                              value="top_0.005" if "top_0.005" in points else keys[0],
                              format_func=lambda s: f"{float(s.replace('top_', '')):.1%}")
    k = points[chosen]
    cols = st.columns(4)
    for col, (label, value) in zip(cols, [
        ("Review slots", f"{k['rows']:,}"), ("Fraud captured", f"{k['fraud_captured']:,}"),
        ("Precision@K", f"{k['precision']:.2%}"), ("Recall@K", f"{k['recall']:.2%}")]):
        col.metric(label, value)
    st.caption("拖动滑块可比较固定名额下的测试集表现。该切换不改变预警队列的验证集阈值。")
    with st.expander("完整 Review-capacity curve"):
        show_table(pd.DataFrame([{"Review share": key.replace("top_", ""), **v}
                                 for key, v in points.items()]))
    left, right = st.columns(2)
    with left:
        jump("cases", "下一步 · 调查预警", "portfolio_cases", primary=True)
    with right:
        jump("governance", "查看模型与 LLM 治理", "portfolio_governance")


def governance(source):
    heading("模型与 LLM 治理", "Model & LLM governance　 /　核对评测范围、证据质量和工具开销。")
    folder, metrics = model_data(source)
    model, llm, agent = st.tabs(["训练与解释", "LLM 与政策检索", "Agent 评测"])
    with model:
        st.subheader("时间切分与数据来源")
        show_table(pd.DataFrame.from_dict(metrics["splits"], orient="index").rename_axis("split").reset_index())
        with st.expander("Dataset and split governance"):
            st.json({k: metrics[k] for k in ("dataset", "splits", "methodology")})
        st.subheader("Global permutation importance")
        file = folder / "feature_importance.csv"
        if file.is_file():
            data = pd.read_csv(file)
            st.bar_chart(data.set_index("feature")["importance_mean"])
            show_table(data)
        else:
            st.info("重新训练后可查看特征重要性。")
        st.caption("单特征替换只说明模型对该输入的敏感程度，不能据此推断因果关系。")
    with llm:
        st.subheader("LLM evaluation status")
        manifest = read_json(folder / "llm_eval_manifest.json", {})
        path = folder / "llm_eval_summary.csv"
        if path.is_file():
            if not manifest.get("is_real_llm_comparison"):
                st.info("离线 mock 用于检验输出格式和引用。无法用它判断真实模型或提示词优劣。")
            if manifest:
                st.json(manifest, expanded=False)
            show_table(pd.read_csv(path))
        else:
            st.caption("该数据集尚无 LLM 评测。")
        retrieval = read_json(PATHS.artifacts / "retrieval_metrics.json")
        if retrieval:
            st.subheader("政策检索评测")
            st.caption(f"独立测试集共 {retrieval['cases']} 个查询，只作功能验证。")
            show_table(pd.DataFrame([{k: v for k, v in retrieval.items() if k != "details"}]))
            with st.expander("检索明细"):
                show_table(pd.DataFrame(retrieval["details"]))
        jump("agent", "试用政策检索", "gov_retrieval")
    with agent:
        st.subheader("Investigation strategy evaluation")
        st.caption("三个合成案例 · 两种调查流程 · 离线工具覆盖率检查")
        path = PATHS.artifacts / "agent_eval_summary.csv"
        if path.is_file():
            show_table(pd.read_csv(path))
        elif bundled_cases():
            show_table(evaluate_strategies(bundled_cases())[1])
        st.write("100 个独立合成场景的对照评测可在 A/B 实验平台 → 效果看板 → Agent 对照查看。")
        jump("experiments", "进入实验平台", "gov_ab")
