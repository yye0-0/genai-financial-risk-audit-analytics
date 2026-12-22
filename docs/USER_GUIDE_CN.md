# 金融风控与智能审计使用指南

用一笔随附的交易试试整个流程。你可以查看它为什么被选中、Agent 查到了哪些资料、模型简报引用了哪些证据，最后由自己提交复核结论。所有示例均为模拟数据，界面默认使用离线模式。

[项目首页](../README.md) · [建模报告](EXPERIMENT_REPORT.md) · [Agent 评测](AGENT_EVALUATION.md) · [实验方案](AB_TEST_DESIGN.md) · [实验报告](AB_TEST_REPORT.md)

## 1. 启动应用

### 已经在 Windows 上使用过这个项目

在仓库根目录打开 PowerShell。若旧版服务正在运行，先在它的窗口按 Ctrl+C 停止服务。下方命令沿用已有虚拟环境，保留本地 `.env`。

```powershell
git pull --ff-only origin main
$py = ".\.deepseek-venv\Scripts\python.exe"
& $py -m pip install -e .
& $py -m streamlit run app.py --server.address 127.0.0.1
```

### 第一次安装

建议安装 Git 和 Python 3.12。下面的命令不需要运行 `Activate.ps1`。

```powershell
git clone https://github.com/yye0-0/genai-financial-risk-audit-analytics.git
cd genai-financial-risk-audit-analytics
python -m venv .deepseek-venv
$py = ".\.deepseek-venv\Scripts\python.exe"
& $py -m pip install -e .
& $py -m streamlit run app.py --server.address 127.0.0.1
```

在 macOS 或 Linux 上使用以下命令。

```bash
git clone https://github.com/yye0-0/genai-financial-risk-audit-analytics.git
cd genai-financial-risk-audit-analytics
python3 -m venv .venv
.venv/bin/python -m pip install -e .
.venv/bin/python -m streamlit run app.py --server.address 127.0.0.1
```

打开终端显示的本地网址，通常为 [http://localhost:8501](http://localhost:8501)。后续命令使用 PowerShell 写法。新开终端时需重新设置 `$py`。在 macOS 或 Linux 上将 `& $py` 替换为 `.venv/bin/python`。

![应用首页，左侧列出全部工作区，右侧提供模型比较与调查入口](landing.png)

## 2. 跟着一笔预警完成调查

**先看总量。** 在「风控总览」拖动 Review share，比较不同审核名额下的 Precision@K 和 Recall@K。随附的历史结果来自 PaySim 完整测试期。已保存的 60 个案例经过分层抽样，不能用于推断整个测试集的欺诈率。

**再选案例。** 在左侧「数据来源」选择「随附案例」。进入「案例调查」，选 Model alerts 中的 `CASE-000120`。这笔 CASH_OUT 的 Amount 和 Origin balance 都是 92,735.71。检查 RF_BALANCE_DRAIN 与 RF_MODEL_ALERT 分别对应哪条政策。Priority score 表示复核优先级，Calibrated model score 表示模型输出。

![案例调查中的风险信号和脱敏账户](case.png)

**核对证据。** 展开「政策依据与 Agent 取证」。PaySim 没有账户历史和网络图，系统会把相应工具状态写作 unavailable。展开「查看规则依据及模型阈值」检查分数与阈值。只有明确开启 Evaluation mode 才会显示参考标签和 False negatives 选项。

**生成简报。** 保持 Offline contract mock，点击 Generate analyst brief。展开 Evidence & uncertainties 检查引用。若想接入真实模型，先读下方的可选配置。简报经过结构、案例编号、风险标签和建议行动校验，仍需人工检查内容。

**提交复核。** 选择 Case status，例如 `REVIEWING`。在 Analyst notes 填写演示备注，例如“金额与付款前余额相同，缺少对手方资料，需要补充核验”。点击 Save disposition。每次保存追加一条带时间、案例号和模型版本的记录。

**下载和追溯。** 点击 Download case report 导出当前案例、工具证据、已生成的简报和历史事件。再进入「审计记录」按 Case ID 查看每次操作或单独导出事件。简报保留在当前会话中，若要保留当前生成版本，请及时下载报告。审计数据库保存人工处理结果。

## 3. 分别体验其他模块

| Module | Suggested action | What to check |
|---|---|---|
| Agent 与政策 | 比较 AML-DEMO-001、002、003，调整 Tool budget | 低风险 002 的动态流程调用 3 次，固定流程调用 5 次 |
| 政策检索 | 在 Agent 页面选择政策检索，输入 POL-002 或 balance depletion | 来源 ID、政策文本和检索分数 |
| 模型与 LLM 治理 | 切换训练与解释、LLM 与政策检索、Agent 评测 | 时间切分、特征重要性、四种提示词的结构校验及证据覆盖 |
| A/B 实验平台 | 在实验中心运行离线演示后打开效果看板 | 先看 A/A 和样本量，再比较耗时、准确率、风险及成本 |
| 使用指南 | 展开所需的运行命令 | 选对解释器、数据来源和可选模型 |

![Agent 低风险案例的两种工具路径](traces.png)

三个 AML 示例独立于 PaySim 队列。它们提供额外的虚构上下文，不能用来补全 PaySim 案例缺失的信息。A/B 平台的真人试验使用独立的 40 个合成案例，操作前请阅读[分组与统计约定](AB_TEST_DESIGN.md)。

## 4. 切换数据或重新训练

| Source | Availability | Audit database |
|---|---|---|
| 随附案例 | 克隆后即可用，含已保存的风险信号 | `artifacts/sample_audit.sqlite3` |
| 本地评分队列 | 保留原有建模流程产生的评分文件时优先打开 | `artifacts/case_audit.sqlite3` |
| 演示训练队列 | 运行下方演示训练后可见 | `artifacts/demo/case_audit.sqlite3` |

如果只想快速体验，保留随附案例即可。要使用单个特征的敏感性分析，先在另一个终端运行以下命令。

```powershell
$py = ".\.deepseek-venv\Scripts\python.exe"
& $py run_demo.py
```

脚本读取 `data/raw/demo_paysim.csv` 的 2 万笔演示交易，写入 `artifacts/demo/`。刷新页面，选择「演示训练队列」，在案例中展开 Model sensitivity explanation 并点击 Calculate local sensitivity。只加载自己训练或信任的模型文件。

需要完整 PaySim 时，先配置 Kaggle 账号并确认本地资源。以下命令会更新 `artifacts/` 的模型、评分和评测数据，先备份所需结果。已有完整 CSV 时跳过前两行。

```powershell
& $py -m pip install kaggle
& $py scripts/download_paysim.py
& $py -m src.modeling --data data/raw/PS_20174392719_1491204439457_log.csv
& $py -m src.pipeline --cases 60
& $py scripts/evaluate_retrieval.py
& $py -m src.evaluation --provider mock
& $py -m src.agent_evaluation
```

## 5. 可选模型和测试

离线演示无须充值。启用真实模型时安装可选依赖。

```powershell
& $py -m pip install -e ".[llm]"
if (-not (Test-Path .env)) { Copy-Item .env.example .env }
notepad .env
```

若使用 DeepSeek，`OPENAI_BASE_URL` 设为 `https://api.deepseek.com`，`OPENAI_API_KEY` 填写 DeepSeek 密钥，`LLM_MODEL` 使用账号实际可用的模型 ID。重启应用，在案例调查的生成设置中选择 OpenAI-compatible API。该选项按配置的地址调用，点击生成可能产生费用。不要上传 `.env`、客户资料、个人信息或真实处理记录。

使用本地服务时先在本机启动 Ollama，`OLLAMA_MODEL` 填写已安装的模型名，在生成设置里选择 Local Ollama。这个选项访问回环地址，使用本地占位密钥。

```powershell
& $py -m pip install -e ".[dev,analysis]"
& $py -m pip check
& $py -m pytest -q --basetemp=.pytest-temp-risk
& $py scripts/run_investigation.py --case AML-DEMO-001
& $py -m src.experiments demo --mixed
```

## 6. 常见问题

| Symptom | Resolution |
|---|---|
| 仍然只显示 A/B | 先检查 `git log -1 --oneline`。重启正确项目目录下的服务，打开根网址或点击「项目首页」。带 `?page=experiments` 的地址会直接打开实验平台。 |
| PowerShell 禁止执行脚本 | 使用 `& $py` 直接调用环境里的 Python，跳过激活脚本。 |
| 只看到随附案例 | 完整队列和训练包没有随仓库分发。想体验本地训练时运行 `run_demo.py`。 |
| 找不到原来的审核历史 | 检查左侧是否选择了原来的「本地评分队列」，以及原有 `artifacts/case_audit.sqlite3` 是否还在本地。 |
| HTTP 402 | 检查配置的服务商余额，或切换回 Offline contract mock。 |
| pytest 临时目录拒绝访问 | 使用 `--basetemp=.pytest-temp-risk` 并保留专用目录，pytest 会清空该目录的内容。 |
| 表格加载或依赖报错 | 在项目根目录使用同一虚拟环境重新执行 `& $py -m pip install -e .` 和 `& $py -m pip check`。 |

本地页面没有多用户登录或授权管理。以上流程用于合成数据演示和实验，系统不会实际操作账户。
