"""Overview, getting started instructions and run-specific links."""
from __future__ import annotations

import streamlit as st

from ..config import PATHS
from .data import PAYSIM_SHA, SNAPSHOT, read_json
from .nav import REPO, jump, heading

MODULES = [
    ("overview", "风控总览", "从交易规模和欺诈率开始，对比五种评分方法，查看审核名额变化对召回率的影响。", "查看模型表现"),
    ("cases", "案例调查", "在预警队列中选一笔交易，核对风险信号、规则和政策，生成可追溯的 AI 调查简报。", "进入预警队列"),
    ("agent", "Agent 与政策", "用三个带上下文的案例逐步查看工具调用，比较固定流程与动态调查，检索政策原文。", "查看取证过程"),
    ("audit", "审计记录", "追溯人工复核、改判和备注，按案例回到原始证据，下载包含处理历史的报告。", "查看处理记录"),
    ("governance", "模型与 LLM 治理", "核对时间切分和特征重要性，查看四种提示词的评测记录、政策检索和 Agent 指标。", "检查评测结果"),
    ("experiments", "A/B 实验平台", "对比等预算队列，开展 A/A 与 A/B 审核试验，检查质量、分层效果和成本假设。", "打开实验平台"),
]


def overview_chart(metrics):
    rows = []
    for key, name in [("hist_gradient_boosting", "HGB"), ("logistic_regression", "Logistic regression"),
                      ("hgb_balance_signature_ablation", "HGB ablation"),
                      ("isolation_forest", "Isolation Forest"), ("legacy_flag_rule", "Legacy flag")]:
        if key not in metrics["test"]:
            continue
        value = float(metrics["test"][key]["average_precision"])
        rows.append(f'<div class="chart-row"><span>{name}</span><div class="track">'
                    f'<div class="bar" style="width:{value * 100:.3f}%"></div></div><b>{value:.4f}</b></div>')
    n = metrics["test"][metrics["champion"]]["support"]
    note = ("PaySim 模拟数据 · 去除余额特征后，模型表现明显下降。"
            if metrics["dataset"]["sha256"] == PAYSIM_SHA else "本地模型结果 · 按完整时间步划分的测试集。")
    return (f'<div class="chart-panel"><div class="chart-title">PR-AUC <span>Test set · {n:,}</span></div>'
            + "".join(rows) + f'<div class="chart-note">{note}</div></div>')


def home(source):
    metrics = source.metrics if source else read_json(PATHS.artifacts / "model_metrics.json")
    chart = overview_chart(metrics) if metrics else ""
    if source and source.label == SNAPSHOT:
        count = len(read_json(source.path / "eval_cases.json"))
        available = f"随附 {count} 个案例 · 可离线体验"
    elif source:
        available = "本地队列已就绪 · 可离线体验"
    else:
        available = "可直接体验独立 Agent 示例"
    st.markdown(f"""<div class="hero"><div>
    <div class="eyebrow">GENAI &nbsp; / &nbsp; FINANCIAL RISK &amp; AUDIT</div>
    <h1>金融风控与智能审计</h1>
    <div class="lead">从一笔交易的风险评分开始，跟随 Agent 收集证据，生成调查简报并由人工复核。再用实验评估策略的效果与成本。</div>
    <div class="sample">{available}</div></div>{chart}</div>""", unsafe_allow_html=True)
    left, mid, right = st.columns([1.1, 1, 1])
    with left:
        jump("cases" if source else "agent", "开始调查一笔交易  →" if source else "查看 Agent 示例  →",
             "start_case", primary=True)
    with mid:
        jump("guide", "使用指南与运行命令", "home_guide")
    with right:
        jump("overview", "查看 PaySim 风控总览", "home_portfolio")
    st.markdown('<div class="section-header">完整工作流<span>选择任意模块开始，左侧可随时切换</span></div>',
                unsafe_allow_html=True)
    for start in (0, 3):
        for i, col in enumerate(st.columns(3), start):
            page, name, text, button = MODULES[i]
            with col, st.container(border=True):
                st.markdown(f'<div class="module"><strong><span class="tag">0{i+1}</span>{name}</strong>'
                            f'<div>{text}</div></div>', unsafe_allow_html=True)
                jump(page, button, "module_" + page)
    st.subheader("第一次使用")
    st.write("1. 点击「开始调查一笔交易」，从 Model alerts 中选一个案例，核对风险分数和规则出处。")
    st.write("2. 展开「政策依据与 Agent 取证」，检查哪些资料可用。点击 **Generate analyst brief** 生成离线简报。")
    st.write("3. 选择 Case status、填写 Analyst notes，点击 **Save disposition**，再下载 JSON 报告。")
    st.caption("默认使用离线规则和 mock。模型只辅助调查，所有复核决定由人提交。案例、模型评测和模拟实验的样本范围各自独立。")
    links()


def links():
    st.markdown(f"[项目源码]({REPO})　·　[建模报告]({REPO}/blob/main/docs/EXPERIMENT_REPORT.md)"
                f"　·　[Agent 评测]({REPO}/blob/main/docs/AGENT_EVALUATION.md)"
                f"　·　[A/B 设计]({REPO}/blob/main/docs/AB_TEST_DESIGN.md)"
                f"　·　[实验结果]({REPO}/blob/main/docs/AB_TEST_REPORT.md)")


def guide(source):
    heading("使用指南", "从第一笔调查到独立复现实验。命令在仓库根目录运行。")
    if source:
        st.info(f"当前数据来源为{source.label}。{source.description}。左侧可以切换已生成的数据。")
    st.subheader("01　离线走完一次调查")
    st.markdown("""
1. 打开 **风控总览**，查看时间切分、模型对比和 Top-K 审核容量。图表分母为完整测试窗口。
2. 打开 **案例调查**，选取 Model alerts 中的一笔。查看 Risk level、Priority score 和命中规则。首次使用时可直接读随附案例。只有开启 Evaluation mode 才会显示参考标签和漏报筛选。
3. 展开 **政策依据与 Agent 取证**。PaySim 缺失历史或关系信息时会标明 unavailable。要体验完整工具链，在 **Agent 与政策** 查看 AML-DEMO-001，也可以检索英文政策关键词。
4. 点击 **Generate analyst brief**。默认 mock 不联网。核实简报中的证据、引用和不确定性，选择 Case status、填写 Analyst notes，点击 **Save disposition**。
5. 在 **审计记录** 找到该条事件，回到原案例或下载 JSON。记录保存在本地，随附样本、完整队列和演示训练的记录分别存放。
6. 在 **模型与 LLM 治理** 核对模型来源、特征重要性、提示词和检索评测。最后到 **A/B 实验平台** 运行离线演示。真人审核、模拟行为和模型调用各自单独统计。
""")
    a, b = st.columns(2)
    with a:
        jump("cases", "进入案例调查", "guide_case", primary=True)
    with b:
        jump("agent", "试用 Agent 取证", "guide_agent")
    st.subheader("02　运行与复现")
    with st.expander("首次安装或更新 · Windows PowerShell", expanded=True):
        st.write("已创建虚拟环境时跳过第一行。使用现有环境可直接运行最后一行。")
        st.code(r"""python -m venv .deepseek-venv
$py = ".\.deepseek-venv\Scripts\python.exe"
& $py -m pip install -e ".[dev,analysis]"
& $py -m streamlit run app.py --server.address 127.0.0.1""", language="powershell")
        st.caption("macOS / Linux 可创建 .venv，再用 .venv/bin/python 代替 & $py。下方 python 指已安装项目的解释器。")
    with st.expander("用 2 万笔演示交易重新训练模型"):
        st.write("可选。首次体验不需要训练。运行后刷新页面，在左侧选择「演示训练队列」查看模型敏感性。")
        st.code("python run_demo.py", language="bash")
        st.caption("模型和评分结果保存在 artifacts/demo/，与完整 PaySim 结果隔离。")
    with st.expander("下载并复现完整 PaySim 流程"):
        st.warning("需要已配置的 Kaggle 账号、足够的内存与磁盘。以下命令会重建 artifacts/ 下的模型、队列和评测文件，先保留需要的原始结果。")
        st.code("""python -m pip install kaggle
python scripts/download_paysim.py
python -m src.modeling --data data/raw/PS_20174392719_1491204439457_log.csv
python -m src.pipeline --cases 60
python scripts/evaluate_retrieval.py
python -m src.evaluation --provider mock
python -m src.agent_evaluation""", language="bash")
        st.caption("重新打开应用后选择「本地评分队列」。本地模型包可用于逐笔敏感性分析，请只加载自己训练或信任的文件。")
    with st.expander("可选模型 · DeepSeek 与 Ollama"):
        st.write("默认 mock 可离线运行。需要真实模型时，在已安装项目的环境中安装可选依赖。")
        st.code('python -m pip install -e ".[llm]"', language="bash")
        st.write("DeepSeek 使用兼容 SDK。在项目根目录的 .env 中配置以下字段。保留已创建的文件，密钥只在本地填写。")
        st.code("OPENAI_BASE_URL=https://api.deepseek.com\nOPENAI_API_KEY=<your-key>\nLLM_MODEL=<available-model-id>", language="ini")
        st.write("重启后在案例调查的生成设置中选 OpenAI-compatible API，仅在生成时发送脱敏案例。会消耗服务商额度。HTTP 402 请检查余额。")
        st.write("本地模型可选 Ollama。先启动本机兼容服务，并通过 OLLAMA_MODEL 指定已安装模型。")
    with st.expander("Agent、实验与自动化测试"):
        st.code("""python scripts/run_investigation.py --case AML-DEMO-001
python -m src.agent_evaluation
python -m src.experiments demo --mixed
python -m pytest -q --basetemp=.pytest-temp-risk""", language="bash")
        st.caption("pytest 会清空指定的临时目录，请使用专用目录。实验结果保存在 artifacts/experiments/。")
    st.subheader("03　如何解释结果")
    st.write("随附案例经过分层抽样，只用于操作演示。PaySim 模拟器有明显的余额特征，去掉这些特征后的结果更能提示模型局限。离线 mock 用于检查结构，模拟的 A/B 收益不能视为真实节省。")
    links()
