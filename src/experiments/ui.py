"""Local-only review pilot and experiment dashboards for the existing Streamlit app."""
from __future__ import annotations

import json
import os
from pathlib import Path

import pandas as pd
import streamlit as st

from ..investigation import run_investigation
from . import OUTPUT, settings
from .cases import ACTIONS, POLICY_TEXT, scenarios
from .pilot import LABELS, analyse, assistance
from .power_analysis import plan
from .roi import assumptions, estimate
from .runner import cached_assistance, demo
from .segmentation import contrasts
from .store import database, init_pilot, next_task, query, record, submit

PAGES = ["实验中心", "审核工作台", "效果看板", "分层分析", "成本与 ROI", "迭代建议"]
TRIALS = {"模拟 A/B": "simulation_ab", "模拟 A/A": "simulation_aa",
          "真人 A/A": "human_aa", "真人 A/B · 规则辅助": "human_ab_offline",
          "真人 A/B · 云端预生成": "human_ab_openai", "真人 A/B · 本地模型预生成": "human_ab_ollama"}
MODES = {"离线规则": "offline", "云端模型": "openai", "本地模型": "ollama"}
RATES = {"accuracy", "unsafe_rate", "override_rate", "edit_rate", "adoption_rate", "assistance_view_rate",
         "completion_rate", "recall", "precision", "amount_recall", "fpr", "review_rate",
         "action_accuracy", "success", "evidence_recall", "override_b"}


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else None


def table(frame):
    frame = frame.copy()
    for k in frame.columns:
        if k in RATES:
            frame[k] = frame[k].map(lambda x: "—" if pd.isna(x) else f"{x:.2%}")
        elif k == "delta_accuracy":
            frame[k] = frame[k].map(lambda x: f"{100*x:+.2f} pp")
        elif k in ("seconds", "mean_seconds", "cases_per_hour", "delta_seconds"):
            frame[k] = frame[k].round(2)
    st.dataframe(frame, hide_index=True, use_container_width=True)


def cards(*values):
    for col, (name, value) in zip(st.columns(len(values)), values):
        col.metric(name, value)


def center(out, cfg):
    st.title("风控策略实验中心")
    st.caption("离线回测  /  随机审核试验  /  Agent 对照评测")
    result = read_json(out / "replay.json")
    sim = read_json(out / "simulation.json")
    bench = read_json(out / "agent_offline.json")
    cards(("Review budget", f"{cfg.capacity:.1%}"), ("Pilot design", "8 × 20"),
          ("Blocks", "40"), ("Agent cases", "100"))
    st.subheader("从演示数据开始")
    st.write("用随附的 2 万笔合成交易回测，在独立数据库中模拟 A/A 和 A/B，再比较三种调查流程。"
             "不读取个人交易，不发起模型请求，不改动真人记录。")
    if result and result["file"] != "demo_paysim.csv":
        st.info("当前目录已有自定义回测。为保留它，请在新的输出目录运行演示。")
    elif st.button("运行离线演示" if not sim else "重新计算离线演示", type="primary"):
        with st.spinner("训练评分模型并复算试验…"):
            demo(out, cfg)
        st.rerun()
    if result and sim and bench:
        st.success("离线结果已就绪。左侧可查看分层、估算成本或开始独立的真人试验。")
        st.markdown("**最近一次本地计算**")
        display = pd.DataFrame([
            ["风控策略", result["file"], f'{result["metrics"]["A_model"]["rows"]:,.0f} 笔测试交易', "相同审核名额"],
            ["审核提效", "行为模拟", "160 条模拟提交", "耗时 / 准确率 / 误放"],
            ["调查流程", "离线规则", f'{bench["cases"]} 个合成案例', "证据覆盖 / 工具开销"],
        ], columns=["Experiment", "Source", "Sample", "Focus"])
        table(display)
    p = plan(cfg)
    with st.expander("试验设计与样本量", expanded=not bool(sim)):
        st.write(f"先做 A/A 验证。A/B 的主要指标是首次打开到提交的平均秒数，目标降低 "
                 f"{cfg.target_reduction:.0%}。准确率非劣效界值为 {cfg.accuracy_margin:.1%}，"
                 f"高风险误放上限为 {cfg.unsafe_limit:.1%}。")
        st.write(f"假设基线 {cfg.baseline_seconds:g} 秒，区组差标准差 {cfg.block_sd_seconds:g} 秒，"
                 f"双侧 α={cfg.alpha}，功效 {cfg.power:.0%}。时间指标约需 {p['blocks_required']} 个区组。"
                 f"40 个区组的最小可检测差异约 {p['mde_seconds']:.1f} 秒。")
        st.warning(f"若基线准确率为 90%，独立样本近似下质量检验每组就约需 "
                   f"{p['accuracy_n_per_arm_independent']:,} 次。重复审核有相关性，当前只适合小规模试点。")


def workspace(out, cfg):
    st.title("审核工作台")
    st.caption("仅供本机合成案例试验。编号用于分配任务，不提供身份认证。请勿填写个人信息。")
    trial_name = st.selectbox("真人试验", list(TRIALS)[2:])
    trial = TRIALS[trial_name]
    aa = trial == "human_aa"
    mode = "offline" if aa else trial.split("_")[-1]
    key, reports = "offline_rules", {}
    if mode != "offline":
        key, reports = cached_assistance(out, cfg, mode,
                                         [s.key for s in scenarios(cfg.seed) if s.split == "pilot"])
        st.caption("辅助建议来自已固定的模型输出。计时不包括预生成耗时，本页面不会调用 API。")
    elif not aa:
        st.caption("辅助建议来自离线规则。此试验测量界面辅助效果。")
    reviewer = st.selectbox("审核员编号", ["请选择"] + [f"R{n:02}" for n in range(1, 9)], key=trial)
    if reviewer == "请选择":
        st.info("每位参与者固定使用一个编号。首次打开案例开始计时，刷新不会重置。")
        return
    with database(out / f"{trial}.sqlite3") as db:
        pool = init_pilot(db, cfg, aa=aa, assistance_id=key)
        task = next_task(db, reviewer)
        if task is None:
            st.success("已完成 20 个案例。感谢参与。")
            return
        i = task["id"]
        s = pool[task["case_id"]]
        prefix = f"{trial}_{i}"
        st.progress((task["position"] - 1) / 20, text=f"第 {task['position']} / 20 题")
        if not db.execute("SELECT 1 FROM experiment_exposure WHERE assignment_id=?", (i,)).fetchone():
            if not st.button("打开案例并开始计时", type="primary", key=prefix + "_open"):
                return
            record(db, i, "open")
            db.commit()
            st.rerun()
        events = {r[0] for r in db.execute("SELECT event FROM review_events WHERE assignment_id=?", (i,))}
        st.subheader(s.key)
        cards(("Type", s.kind), ("Amount", f"{s.amount:,.0f}"), ("Risk", s.risk))
        st.write(POLICY_TEXT)
        if "evidence" not in events:
            if not st.button("查看原始证据", key=prefix + "_evidence"):
                return
            record(db, i, "evidence")
            db.commit()
            st.rerun()
        raw = run_investigation(s.case, "fixed_workflow").evidence
        names = ("交易与初筛", "账户历史", "对手方", "网络关系", "审核规则")
        for label, item in zip(names, raw):
            with st.expander(label, expanded=label in ("账户历史", "对手方", "网络关系")):
                if item.status != "available":
                    st.warning("资料不可用")
                st.json(item.payload)
        draft = suggestion = None
        if task["assisted"]:
            if "assist" in events or st.button("查看辅助建议", key=prefix + "_assist"):
                if "assist" not in events:
                    record(db, i, "assist")
                    db.commit()
                    st.rerun()
                suggestion, draft = assistance(s, reports.get(s.key))
                st.info(draft)
                if st.button("将建议填入备注", key=prefix + "_copy"):
                    st.session_state[prefix + "_notes"] = draft
        action = st.radio("你的决定", list(ACTIONS), format_func=LABELS.get,
                          index=None, horizontal=True, key=prefix + "_action")
        notes = st.text_area("审核依据", key=prefix + "_notes")
        reason = None
        if suggestion and action and action != suggestion:
            reason = st.selectbox("改判原因", ["证据不足", "风险被低估", "风险被高估", "资料冲突", "其他"],
                                  index=None, key=prefix + "_reason")
        if st.button("提交并进入下一题", type="primary", key=prefix + "_submit"):
            if not action or not notes.strip() or (suggestion and action != suggestion and not reason):
                st.error("请选择决定、填写审核依据，并在改判时选择原因。")
                return
            submit(db, i, action, notes, cfg, suggestion=suggestion, draft=draft, reason=reason)
            st.rerun()


def policy_panel(result):
    if not result:
        st.info("请先到实验中心运行离线演示。")
        return
    st.subheader("固定审核量回测")
    st.caption(f"输入文件 {result['file']} · 以完整时间步切分 · 仅在验证集确定校准和配额")
    frame = pd.DataFrame.from_dict(result["metrics"], orient="index").rename_axis("policy").reset_index()
    table(frame[["policy", "alerts", "tp", "fp", "recall", "precision", "amount_recall", "fpr", "review_rate"]])
    st.caption("A 只用模型分数。signals_only 增加异常与规则信号。quota_only 只增加分组配额。B 同时采用两种改动。")
    st.write("B − A 配对区间。按连续 6 个时间步重抽，条件为本次已选定的队列。")
    table(pd.DataFrame(result["paired"]).T.rename_axis("metric").reset_index())
    st.caption("scenario_net 以交易数据单位和可调拦截假设估算，不能计为实际收益。")
    with st.expander("分组结果与数据指纹"):
        table(pd.DataFrame(result["segments"]))
        st.json({k: result[k] for k in ("sha256", "splits", "shares", "assumptions")})


def agent_panel(out):
    mode = MODES[st.selectbox("评测来源", list(MODES))]
    result = read_json(out / f"agent_{mode}.json")
    if not result:
        st.info("该来源尚无评测。离线演示不联网，真实模型需在命令行主动启用。")
        return
    st.subheader(f"调查流程对照 · {result['model']}")
    st.caption(f"{result['cases']} 个合成案例。成功要求行动、引用、异常识别和必要证据均符合预设。"
               "离线规则只验证工作流。模型计费缺失时留空。")
    agents = pd.DataFrame(result["summary"])
    table(agents[["strategy", "cases", "success", "action_accuracy", "evidence_recall",
                  "unsafe_high_count", "avg_tools"]])
    with st.expander("模型费用、耗时与结构化校验明细"):
        table(agents)
    if result.get("routing"):
        route = result["routing"]
        st.markdown("**独立留出集上的分流验证**")
        st.write(f"共 {route['eligible']} 题，{route['deferred']} 题转人工。只在共同自动处理的案例上对比质量。"
                 f"全部案例净减少 {route['tools_saved']} 次工具调用、{route['calls_saved']} 次模型请求。")
        table(pd.DataFrame(route["paired"])[["strategy", "cases", "success", "unsafe_high_count",
                                             "avg_tools", "model_calls"]])
        st.caption("转人工案件的耗时、成本和正确率尚未观测。工具调用减少不能直接推导为业务收益。")
    path = out / f"agent_{mode}.csv"
    if path.exists():
        with st.expander("按案例类型查看失败和工具开销"):
            rows = pd.read_csv(path)
            table(rows.groupby(["category", "strategy"], as_index=False).agg(
                n=("case_id", "size"), success=("success", "mean"), unsafe=("unsafe", "sum"),
                calls=("tool_calls", "mean"), latency_ms=("latency_ms", "median")))


def roi_panel(metrics, cfg):
    st.subheader("月度产能情景测算")
    st.caption("按本次两组耗时外推。人力折算价值不等于现金利润。风险净变化为正代表减少损失。")
    names = ["Monthly cases", "Hourly rate (¥)", "Assistance / case (¥)", "QA / case (¥)",
             "Monthly fixed cost (¥)", "Risk savings (¥)"]
    cols = st.columns(3)
    values = {}
    for i, (k, v) in enumerate(assumptions(cfg).items()):
        values[k] = cols[i % 3].number_input(names[i], value=float(v),
                                             min_value=None if k == "risk_delta" else 0.0)
    result = estimate(*metrics.set_index("arm").loc[["A", "B"], "mean_seconds"], **values)
    cards(("Hours saved", f"{result['hours']:,.1f} h"), ("Extra cost", f"¥{result['expense']:,.0f}"),
          ("Scenario net", f"¥{result['scenario_net']:,.0f}"),
          ("ROI", "—" if result["roi"] is None else f"{result['roi']:.1%}"))
    if result["break_even_seconds"] is not None:
        st.write(f"按当前假设，每案平均节省 {result['break_even_seconds']:.1f} 秒可达到盈亏平衡。")
    st.warning("成本测算不能替代准确率和误放安全检验。")


def review_panel(page, out, cfg):
    trial = TRIALS[st.selectbox("选择试验", list(TRIALS))]
    if trial.startswith("simulation"):
        st.warning("行为模拟 · 所有审核时间和操作均由设定假设生成。")
    else:
        st.info("真人操作 · 使用合成案例，仅反映本地参与者。")
    path = out / f"{trial}.sqlite3"
    if not path.exists():
        st.info("该试验还没有记录。可先运行离线演示，或进入审核工作台。")
        return
    with database(path) as db:
        meta = db.execute("SELECT design FROM experiment_config").fetchone()
        if not meta or json.loads(meta["design"])["config"] != vars(cfg):
            st.error("当前配置与已保存试验不一致，请恢复原配置。")
            return
        result = analyse(db, cfg)
        gates = result["gates"]
        if "effects" not in result:
            table(query(db, "funnel"))
            st.write(result["decision"])
            return
        metrics = query(db, "metrics")
        if page == "效果看板":
            effect = result["effects"]
            d = effect["seconds"]
            cards(("Time Δ (B − A)", f"{d['delta']:+.1f} s"),
                  ("Relative time Δ", f"{effect['relative_time']:+.1%}"),
                  ("Permutation p", f"{d['p_value']:.4f}"),
                  ("Accuracy Δ", f"{100*effect['correct']['delta']:+.2f} pp"))
            st.write(f"区组重抽的 {(1-cfg.alpha):.0%} 时间差区间为 [{d['low']:.1f}, {d['high']:.1f}] 秒。"
                     f"准确率差单侧下限 {effect['correct']['lower_one_sided']:.1%}。")
            st.info(result["decision"])
            if trial == "simulation_ab":
                simulation = read_json(out / "simulation.json")
                if simulation:
                    with st.expander("先检查 A/A 诊断"):
                        st.write(simulation["aa"]["decision"])
            st.subheader("审核效率与质量")
            table(metrics[["arm", "n", "mean_seconds", "cases_per_hour", "accuracy",
                           "priority_n", "unsafe_clear", "unsafe_rate"]])
            st.caption(f"B 组需升级的 {gates['high_unique']} 个不同案例中，{gates['high_misses']} 个至少误放一次。"
                       f"误放比例单侧上界 {gates['unsafe_upper']:.1%}，仅作诊断。")
            st.subheader("分配与曝光漏斗")
            funnel = query(db, "funnel")
            table(funnel[["arm", "assigned", "opened", "checked_evidence", "completed", "late", "completion_rate"]])
            if not trial.endswith("_aa"):
                table(funnel[["arm", "assistance_available", "viewed_assistance"]])
                table(metrics[["arm", "assistance_view_rate", "adoption_rate", "override_rate", "edit_rate"]])
                st.caption("采纳、改判和改写率以已查看建议的提交为分母。根据实际分组分析所有提交。")
            with st.expander("分组平衡、日期与改判原因"):
                table(pd.DataFrame(result["diagnostics"]))
                for q in ("balance", "daily", "overrides"):
                    table(query(db, q))
        elif page == "分层分析":
            raw = query(db, "segments")
            key = st.radio("切分维度", ["complexity", "type", "risk", "amount"], horizontal=True)
            selected = raw.loc[raw.dimension == key]
            st.bar_chart(selected.pivot(index="segment", columns="arm", values="seconds"))
            table(contrasts(selected))
            table(selected)
            st.caption("以秒为单位。分层结果用于提出假设，不单独宣称显著。空值表示该层没有适用分母。")
        elif trial.endswith("_aa"):
            st.info("A/A 采用同一界面。请切换到 A/B 试验查看提效和成本。")
            st.write(result["decision"])
        elif page == "成本与 ROI":
            roi_panel(metrics, cfg)
        else:
            st.subheader("人工审核")
            st.warning(result["decision"])
            for message in result["next"]:
                st.write("• " + message)
            policy = read_json(out / "replay.json")
            if policy:
                st.subheader("队列策略")
                for message in policy["next"]:
                    st.write("• " + message)
            st.subheader("下一轮验证")
            st.write("冻结新版本，在新参与者和独立案例上先完成 A/A。记录模型等待、未完成任务与改判原因。"
                     "先复验质量和误放，再讨论扩大范围。")


def render():
    cfg = settings()
    st.markdown("""
    <style>
    .block-container {padding-top:3.6rem; max-width:1440px}
    [data-testid="stMetric"] {padding:13px 15px; border:1px solid #829fae42;
        border-top:3px solid #14867a; border-radius:9px; background:#42848608}
    [data-testid="stMetricValue"] {font-size:clamp(1.25rem, 2.1vw, 1.85rem); font-weight:600}
    [data-testid="stSidebar"] [role="radiogroup"] {gap:0.7rem}
    [data-testid="stSidebar"] [role="radiogroup"] label p {font-size:1rem}
    .stApp h1 {font-size:2.05rem; letter-spacing:.01em}
    .stApp h3 {font-size:1.27rem; font-weight:650}
    </style>
    """, unsafe_allow_html=True)
    out = Path(os.getenv("RISK_EXPERIMENT_DIR", str(OUTPUT)))
    page = st.sidebar.radio("实验导航", PAGES)
    st.sidebar.caption("本机试验 · 合成数据 · 人工终审")
    try:
        if page == PAGES[0]:
            center(out, cfg)
        elif page == PAGES[1]:
            workspace(out, cfg)
        else:
            st.title(page)
            if page == "效果看板":
                view = st.radio("实验类型", ["人工审核", "策略回测", "Agent 对照"], horizontal=True)
                if view == "策略回测":
                    return policy_panel(read_json(out / "replay.json"))
                if view == "Agent 对照":
                    return agent_panel(out)
            review_panel(page, out, cfg)
    except ValueError as exc:
        st.error(str(exc))
