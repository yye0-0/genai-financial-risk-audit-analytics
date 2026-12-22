# GenAI Financial Risk & Audit Analytics

**Which transactions deserve a closer look, what evidence supports each alert, and did a new review policy help?** This project follows a mobile-money transaction from fraud scoring through a read-only investigation, an analyst brief, human review and an exportable audit record. A separate experiment lab measures how changes affect time, quality and cost.

[Quick start](#quick-start) · [中文使用指南](docs/USER_GUIDE_CN.md) · [Walkthrough](#investigate-one-alert) · [Architecture](#how-the-system-works) · [Results](#what-the-results-show) · [Reproduction](#reproduce-the-pipeline)

[![Financial risk workspace with portfolio, investigations, Agent tools, audit history, governance and experiments](docs/landing.png)](docs/USER_GUIDE_CN.md)

**Try it offline.** The repository includes 60 scored cases, three fictional investigations, a policy index and recorded model results. A fresh clone can generate an offline brief and save a review without downloading the full dataset, training a model or configuring a paid API.

## Quick start

Use Python 3.12 for the tested setup. From an existing clone, run `git pull --ff-only origin main` and skip the clone and environment creation steps.

### Windows PowerShell

```powershell
git clone https://github.com/yye0-0/genai-financial-risk-audit-analytics.git
cd genai-financial-risk-audit-analytics
python -m venv .deepseek-venv
$py = ".\.deepseek-venv\Scripts\python.exe"
& $py -m pip install -e .
& $py -m streamlit run app.py --server.address 127.0.0.1
```

### macOS and Linux

```bash
git clone https://github.com/yye0-0/genai-financial-risk-audit-analytics.git
cd genai-financial-risk-audit-analytics
python3 -m venv .venv
.venv/bin/python -m pip install -e .
.venv/bin/python -m streamlit run app.py --server.address 127.0.0.1
```

Open the local address printed by Streamlit, typically [localhost:8501](http://localhost:8501). The interface uses Chinese instructions and English metrics. The **使用指南** page includes the commands for training, model configuration, testing and troubleshooting. Commands below use `python` for the same environment. In PowerShell substitute `& $py`, or use `.venv/bin/python` on macOS and Linux.

## Explore the workspace

| Open in the sidebar | What you can do | Output |
|---|---|---|
| **风控总览** · Portfolio | Compare five scoring approaches. Adjust the review share to see how many fraud labels fit the budget. | PR-AUC, Precision@K, Recall@K |
| **案例调查** · Investigation | Select an alert, examine controls and policy evidence, generate a brief and record a decision. | Masked case report with evidence and model version |
| **Agent 与政策** · Evidence | Compare adaptive and fixed tool paths, change the call budget or search for a policy. | Tool trace, availability and policy references |
| **审计记录** · Audit | Reopen reviewed cases and inspect earlier decisions in the selected data source. | Local SQLite events and JSON export |
| **模型与 LLM 治理** · Governance | Inspect temporal splits, feature importance, retrieval checks, prompt contracts and Agent coverage. | Evaluation tables and provenance |
| **A/B 实验平台** · Experiments | Replay policies under the same capacity, simulate a reviewer pilot or collect separate human reviews. | Funnel, uncertainty, guardrails, segments and ROI scenarios |

## Investigate one alert

1. Click **开始调查一笔交易**. In a fresh clone, select `CASE-000120` from **Model alerts**. This fictional cash-out is for 92,735.71 units. Its amount matches the available origin balance.
2. Inspect **RF_BALANCE_DRAIN** and **RF_MODEL_ALERT**. Open **政策依据与 Agent 取证**. PaySim has no customer history or relationship graph, so the Agent records missing evidence explicitly.
3. Keep **Offline contract mock** selected and click **Generate analyst brief**. Review the evidence and uncertainties. The offline adapter checks the integration without sending a request.
4. Set **Case status** to `REVIEWING`, add an evidence-based note and click **Save disposition**. Use **Download case report** for the current JSON. In **审计记录**, inspect the event and reopen the case.
5. In **Agent 与政策**, try `AML-DEMO-002`. On this separate low-risk example the bounded workflow uses three tools and the fixed workflow uses five. Search for `POL-002` in the policy tab.

The app masks account IDs and hides offline labels until **Evaluation mode** is enabled. Use synthetic data and fictional notes only. The local demo has no user authentication. The analyst owns the decision. No tool can block funds or execute arbitrary database commands.

| [Portfolio and review budget](docs/portfolio.png) | [Case evidence and controls](docs/case.png) |
|---|---|
| [![Portfolio metrics and queue capacity](docs/portfolio.png)](docs/portfolio.png) | [![Case investigation with masked account details](docs/case.png)](docs/case.png) |
| [Read-only Agent comparison](docs/traces.png) | [Simulated review experiment](docs/ab-dashboard.png) |
| [![Three versus five calls in a synthetic case](docs/traces.png)](docs/traces.png) | [![Simulated A/B decision with quality guardrails](docs/ab-dashboard.png)](docs/ab-dashboard.png) |

## How the system works

```mermaid
flowchart TD
    A["PaySim transactions"] --> B["Time split and pre-event features"]
    B --> C["Calibrated classifiers"]
    B --> D["Isolation Forest and controls"]
    C --> E["Ranked alert queue"]
    D --> E
    F["Saved evaluation cases"] --> G["Investigate one alert"]
    E --> G
    G --> H["Policy evidence and bounded tools"]
    H --> I["Structured analyst brief"]
    I --> J["Human disposition"]
    J --> K["SQLite history and JSON export"]
    B --> L["Separate policy replay"]
    M["Synthetic scenarios"] --> N["Agent benchmark and reviewer pilot"]
    L --> O["Compare quality, cost and uncertainty"]
    N --> O
```

- **Ranking.** [Features](src/features.py) exclude post-event balances, fraud labels and the legacy flag. [Modeling](src/modeling.py) samples only training negatives. Validation and test retain natural prevalence. Platt scaling and the operating threshold are fitted on validation.
- **Investigation.** The [risk engine](src/risk_engine.py) uses the highest applicable priority floor to avoid double counting. [Policy lookup](src/rag.py) supports exact control IDs and TF-IDF search. The [Agent](src/investigation.py) selects up to five distinct read-only tools and observes each result before selecting another.
- **Review.** The [brief](src/llm.py) has a typed output schema. The [case workspace](src/workspace/cases.py) checks case ID, label and recommended action before displaying it. The [audit store](src/audit_store.py) appends versioned decisions.
- **Evaluation.** The [experiment runner](src/experiments/runner.py) separates offline policy replay, randomized human-review infrastructure, seeded behavior simulation and Agent benchmarking. [SQL](sql/) preserves assignment, exposure and submission counts.

## What the results show

### PaySim fraud ranking

The [recorded modeling run](docs/EXPERIMENT_REPORT.md) used **6,362,620 simulated transactions** and 8,213 fraud labels. Whole time steps define training (1–281), validation (282–355) and test (356–743). The test period contains 1,248,736 transactions and 4,250 positive labels.

| Model | PR-AUC | ROC-AUC | Precision | Recall | Test alerts |
|---|---:|---:|---:|---:|---:|
| HistGradientBoosting | 0.9998 | 1.0000 | 0.4369 | 0.9998 | 9,725 |
| Logistic Regression | 0.7407 | 0.9976 | 0.4886 | 0.8007 | 6,965 |
| HGB without origin-balance signature | 0.5061 | 0.9753 | 0.2789 | 0.6313 | 9,619 |
| Isolation Forest | 0.3350 | 0.9034 | 0.2361 | 0.3711 | 6,679 |
| PaySim legacy flag | 0.0065 | 0.5015 | 1.0000 | 0.0031 | 13 |

The threshold targeted 0.5% of validation transactions and flagged 0.7788% on test. Selecting exactly the top 0.5% on test instead captures 4,249 of 4,250 positive labels in 6,243 slots. **Removing origin-balance features reduces PR-AUC from 0.9998 to 0.5061.** PaySim's injected balance-depletion pattern strongly influences these results. Real-world performance remains unknown.

[Model card](docs/MODEL_CARD.md) · [Metrics and splits](artifacts/model_metrics.json) · [Model comparison](artifacts/model_comparison.csv) · [Feature importance](artifacts/feature_importance.csv)

### Investigation and experiment evidence

| Evaluation | Evidence | Interpretation |
|---|---|---|
| Prompt contracts and retrieval | 60 frozen cases × 4 prompts with a mock adapter. Six retrieval queries. | Checks schema, action agreement and source references. No live-model ranking. |
| Offline investigation | 100 fictional cases, 479 tool calls for the bounded Agent and 500 for fixed collection. | Both obeyed the synthetic policy. Fewer tool calls alone do not establish lower cost or latency. |
| Equal-capacity replay | In a separate 20,000-row demo, both primary queues captured 5 positive labels in 19 slots. | The amount-recall difference was inconclusive. |
| Reviewer simulation | 8 simulated reviewers × 20 tasks per trial. Time fell 16.45% while accuracy fell 2.50 percentage points. | Quality and safety gates blocked rollout. A/A also showed a quality imbalance. No human benefit is claimed. |

[LLM evaluation](docs/LLM_EVALUATION.md) · [Agent evaluation](docs/AGENT_EVALUATION.md) · [Experiment design](docs/AB_TEST_DESIGN.md) · [Results and recommendations](docs/AB_TEST_REPORT.md)

## Reproduce the pipeline

### Choose a data source

| Data source | How to use it | What is available |
|---|---|---|
| 随附案例 | Included in a fresh clone | A stratified [60-case sample](artifacts/eval_cases.json) and saved scores. The sample cannot estimate population fraud prevalence. |
| 演示训练队列 | Run `python run_demo.py` and refresh | Retrain on the shipped 20,000-row demo, inspect sensitivity and run mock evaluation under `artifacts/demo/`. |
| 本地评分队列 | Rebuild from the full dataset below | Retained alerts, false negatives and other test cases from the local scoring run, with a matching model bundle for sensitivity. |

The sidebar lists available sources. An existing scored queue takes priority on startup. Each source uses a separate local audit database. The original queue continues to use `artifacts/case_audit.sqlite3`. The frozen sample uses `artifacts/sample_audit.sqlite3`. Demo training uses `artifacts/demo/case_audit.sqlite3`.

<details>
<summary><strong>Full PaySim training and evaluation</strong></summary>

Use [Kaggle PaySim](https://www.kaggle.com/datasets/ealaxi/paysim1) under its dataset terms. Configure Kaggle credentials before downloading. Skip the first two commands if the CSV already exists. The full run regenerates local results under `artifacts/`, so preserve previous runs you need before starting.

```bash
python -m pip install kaggle
python scripts/download_paysim.py
python -m src.modeling --data data/raw/PS_20174392719_1491204439457_log.csv
python -m src.pipeline --cases 60
python scripts/evaluate_retrieval.py
python -m src.evaluation --provider mock
python -m src.agent_evaluation
```

The recorded dataset SHA-256 is `16910f90577b0d981bf8ff289714510bb89bc71bff7d3f220f024e287e4eea6b`. The full CSV, fitted models, scored transaction queue and local audit databases are excluded from Git. Load only trusted model bundles.

</details>

<details>
<summary><strong>Optional DeepSeek or local Ollama model</strong></summary>

Install the optional SDK using `python -m pip install -e ".[llm]"`. If you use DeepSeek, create a local `.env` from [.env.example](.env.example) only if a local file does not already exist. Set `OPENAI_BASE_URL=https://api.deepseek.com`, `OPENAI_API_KEY` and `LLM_MODEL` to the endpoint, key and a model available to your account. The `openai` provider selects the compatible SDK. Keep keys out of Git.

In **案例调查 → 生成设置**, choose **OpenAI-compatible API** for a hosted brief or **Local Ollama** for a local compatible server at `127.0.0.1:11434`. Set `OLLAMA_MODEL` to a locally installed model. Generating a hosted brief sends the masked case to the configured endpoint and may incur charges. For HTTP 402 check the provider balance. The default UI uses an offline mock.

Run one investigation with the deterministic planner, or explicitly opt into a hosted planner with the second command.

```bash
python scripts/run_investigation.py --case AML-DEMO-001
python scripts/run_investigation.py --case AML-DEMO-001 --planner llm --provider openai
```

For a full prompt benchmark use `python -m src.evaluation --provider openai --output-dir artifacts/experiments/live-prompts`. This can issue 240 paid requests. Use synthetic test data only.

</details>

<details>
<summary><strong>Offline experiments, SQL and randomized pilot</strong></summary>

```bash
python -m pip install -e ".[analysis]"
python -m src.experiments demo --mixed
```

Or open **A/B 实验平台 → 实验中心 → 运行离线演示**. Inspect the policy replay, A/A checks, A/B estimates, uncertainty, segments and cost assumptions. The simulation and human pilot use separate SQLite files under `artifacts/experiments/`. Read the [protocol](docs/AB_TEST_DESIGN.md) before assigning participants. No real reviews are necessary for the demo.

</details>

### Verify the installation

```bash
python -m pip install -e ".[dev]"
python -m pip check
python -m pytest -q --basetemp=.pytest-temp-risk
```

Reserve the temporary directory for pytest, which clears its contents. [Tests](tests/) exercise the offline home, investigation, audit and return flow, workspace navigation, randomized assignments, evidence boundaries, SQL metrics and API opt-in.

## Project map

| Path | Responsibility |
|---|---|
| [app.py](app.py) · [src/workspace](src/workspace/) | Navigation, quick start, portfolio, evidence, cases, audit and governance |
| [src](src/) · [knowledge_base](knowledge_base/) | Models, controls, retrieval, tools, prompts and evaluation |
| [src/experiments](src/experiments/) · [sql](sql/) | Randomization, data collection, statistical analysis and economics |
| [config](config/) · [scripts](scripts/) | Training and study parameters, download and reproduction utilities |
| [artifacts](artifacts/) · [docs](docs/) | Saved metrics, evaluation examples, documented methods and limitations |

## Design references

The workflow presentation draws on [MLflow](https://github.com/mlflow/mlflow), [Evidently](https://github.com/evidentlyai/evidently) and the [Fraud Detection Handbook](https://github.com/Fraud-Detection-Handbook/fraud-detection-handbook). Earlier project references include [AI Financial Compliance & Audit System](https://github.com/Kavya24golla/AI-Financial-Compliance-Audit-System), [FinanceBench](https://arxiv.org/abs/2311.11944) and [TieOutBench](https://github.com/DimaMerc/TieOutBench).

