# A/B 实验设计与运行手册

本项目要回答一个具体问题。在审核人力有限的情况下，改变入队排序或提供调查建议，能否节省时间并维持质量？

| Study | Unit | Control | Treatment | Primary metric |
|---|---|---|---|---|
| Policy replay | 相同测试窗口的交易 | A_model | B_combined | Recall@K |
| Randomized pilot | 审核员与案例组成的 2 × 2 区组 | 同一份证据，人工填写 | 可查看、编辑或拒绝辅助建议 | Mean handling time |
| Agent benchmark | 同一个合成案例 | single_shot、fixed_workflow | bounded_agent | Task success、unsafe close |

只有第二项进行随机干预。回测比较历史队列，Agent 评测比较同题表现。三个实验的样本量、成本和结论分别计算。[结果报告](AB_TEST_REPORT.md)提供独立可核对的数字。

## 1. 从 Windows 开始

在项目根目录的 PowerShell 运行。已有 `.deepseek-venv` 的用户跳过建环境命令。直接指定解释器可绕开激活脚本限制。离线模式无需创建或修改 `.env`。

```powershell
cd C:\Users\29506\genai-financial-risk-audit-analytics
git pull --ff-only origin main
python -m venv .deepseek-venv
$py = ".\.deepseek-venv\Scripts\python.exe"
& $py -m pip install -e ".[analysis,dev]"
& $py -m pip check
& $py -m pytest -q --basetemp=.pytest-temp-ab
& $py -m src.experiments demo --mixed
& $py -m streamlit run app.py --server.address 127.0.0.1
```

`--basetemp` 只用于测试专用的空目录，pytest 会清理里面的内容。没有安装可选的 `analysis` 时仍可运行 `python -m src.experiments`。其他系统可直接用虚拟环境里的 Python 替换 `& $py`。

打开终端显示的本地地址，从项目首页选择「A/B 实验平台」。这里有实验中心、审核工作台、效果看板、分层分析、成本与 ROI、迭代建议。指标名与导出字段保持英文。项目首页还提供风控总览、随附案例调查、Agent 与政策、审计记录、模型与 LLM 治理和使用指南。完整评分队列与单案特征敏感性需先在本地训练。

结果写入 `artifacts/experiments/`。每个协议保留独立的 SQLite 文件。配置、种子、面板来源或模型发生变化时，使用新的输出目录，避免跨版本混合。命令行示例为 `--output artifacts/experiments/v2`，对应的看板可在启动前设置 `$env:RISK_EXPERIMENT_DIR = "artifacts/experiments/v2"`。看板读取仓库的 [experiments.yaml](../config/experiments.yaml)，自定义 `--config` 文件用于命令行分析。

## 2. 按相同审核预算回测

```powershell
& $py -m src.experiments policy
& $py -m src.experiments policy --data data/raw/PS_20174392719_1491204439457_log.csv --output artifacts/experiments/full
```

第二条需要自行取得官方 CSV。该流程分块读取并抽样训练负类，验证和测试窗口仍需足够的内存。切勿用截断的 `scored_transactions.csv` 代替全量测试期。

1. 对输入计算 SHA-256。按整步从早到晚切分约 60% / 20% / 20%。只在训练期抽负类。保留自然验证、测试分布。
2. A 使用去掉付款方余额签名的 HGB 和验证集 Platt 校准。Isolation Forest 只在训练负类上拟合，使用同一套去签名特征。输入排除交易后余额、历史规则标记和欺诈标签。
3. 在验证集固定异常分位参考、金额 P95 和配额。交易类型为 TRANSFER、CASH_OUT、OTHER，配额份额正比于各类验证集欺诈数加 1。按最大余数分配整数席位，空缺按总分补齐。
4. B 将 90% 校准概率、7% 异常分位和 3% 大额转账或提现指示量相加，然后按配额选取。`signals_only` 和 `quota_only` 分别只改变分数和配额。当前权重为预设方案，未按测试集搜索。
5. 在同一测试期固定 K = max(1, floor(N × capacity))，分数相同按原始行顺序。输出 Recall@K、Precision@K、FPR、Amount recall、Review rate 和误报数。此处可以看完整个窗口后排序，线上实时阈值还需单独验证。
6. 按连续 6 个时间步形成区块，每次为所有策略重抽相同区块并复算指标。4,000 次重抽给出 B − A 百分位区间，条件是已选定的名单。区间未计入重新训练和重新排名的不确定性。
7. `scenario_net` = 命中金额 × 假设可阻止比例 − 审核量 × 单案成本 − 误报量 × 附加成本。单位跟随交易输入。默认 25%、12 和 5 均为假设，不能当作实际挽损，也不与人力人民币场景相加。

## 3. 开展随机审核试验

### 执行顺序

1. 先冻结配置和样本，给 8 位参与者各分配一个固定编号 R01–R08。编号不提供身份认证，仅在受控本机演示。勿录入真实客户信息。参与者之间不要讨论答案，测试人员不要提前看参考标签。
2. 在“审核工作台”先选真人 A/A。两组界面完全相同，保留隐藏组别。检查分配、时间戳、曝光、缺失提交、重复操作和顺序效应。若异常，保留原记录并调查。A/A 和 A/B 使用不同种子、案例与数据库。
3. 选择一种独立的真人 A/B。默认 B 为规则摘要。云端或本地模型组只使用事先冻结的 40 份结构化建议。A 和 B 均有相同的原始交易、账户历史、对手、网络和政策，最终决定由人提交。
4. 点击打开后开始计时，查看证据，B 可自选是否展开和复制建议。选择解除预警、补充复核或升级调查，填写依据。若与已查看的建议不一致还需选择原因。刷新恢复首个打开时间，重复提交被拒绝。
5. 收齐预设的 160 份提交再看组间效果。中途只显示漏斗。任何中断都保留，超过 900 秒的提交标为超时，纳入主分析并触发核查。未完成时不标记为成功或零秒。可在另一个终端运行 `python -m src.experiments human --trial ab_offline --mixed`，试验代号还包括 `aa`、`ab_openai` 和 `ab_ollama`。
6. 每份试验单独组织。切勿让参与者依次用不同的模型组重复审核同一批案例。若需要进行下一轮，先按新的种子、参与者和目录建立独立试验。正式部署前还需认证、权限控制、独立盲审标签、数据合规检查和安全的存储。

### 随机化与估计

将 40 个不同案例按复杂度、初筛风险、交易类型排序，同层内随机，相邻配成 20 对，边界可能跨层。8 位审核员随机配成 4 对。每对案例轮转分给两个不重叠的审核员对。在每个 2 × 2 区组内掷一次独立硬币，决定 A/B 与 B/A 的对角线。最后分别打乱每人的题序。

| Check | Expected |
|---|---|
| reviewer × arm | 每人 10 A、10 B |
| case_id × arm | 每题由不同的人审核 2 A、2 B |
| reviewer × case_id | 最多 1 次 |
| block_id × arm | 每个区组每组 2 次，合计 40 个区组 |
| assignment → exposure → submission | 分配固定，打开和提交逐级核查，重复事件去重 |

强制平衡分配的 SRM 直接核对约束。曝光差和提交率用于检测流失。主要分析按分配组进行，B 即使没有查看建议仍属于 B。仅比较查看者会引入自选择偏差。

- `Mean handling time` 从首开到提交，包括填表、阅读和等待。预生成建议的批处理时间由 Agent 日志单独记录。`cases_per_hour` = 3600 / 平均秒数。另报 P50、P95 和前后半程时间。
- 预设双侧 α=0.05、功效 80%、基线 180 秒、区组时间差标准差 55 秒、目标降低 15%。正态近似约需 33 个区组。40 个区组 MDE 约 24.36 秒。功效计算用于规划。
- 每个区组先求 B 平均值减 A 平均值，再对 40 个差值取均值。主要检验以区组为单位随机翻转符号，双侧 Monte Carlo p 值使用加一校正。按区组重抽给出 95% 区间。推断针对固定参与者与案例，不能把 160 次审核当作独立用户。可选交叉随机截距模型使用 reviewer、case_id 并控制 position，仅用于敏感性检查。另需关注学习和跨任务干扰。
- `Accuracy` 比较人工决定和隐藏的合成场景参考行动。要求 B − A 单侧 95% 下限高于 −2 pp。假设准确率 90%，即便忽略聚类也约需每组 2,783 次，当前试点不能证明非劣效。
- `unsafe_rate` 的分母为参考行动应升级的审核次数。额外按不同案例去重，只要 B 有一次错误解除就算一次。以案例为单位的单侧二项上界仅作诊断。要求无误放且上界不超过 1%。当前仅 22 个需升级的不同案例，即使全对也达不到要求。
- `adoption_rate` 是已查看建议的提交中决定一致的比例，`edit_rate` 对比最终备注与草稿。原样采纳与改写后采纳均可能出现。分层按 risk、kind、amount、complexity 探索，不按事后切片决定上线。
- 仅当分组完整、无超时、时间目标和检验通过、质量与安全均满足时，才考虑扩大验证。模拟数据永远不能通过上线门槛。

### 行为模拟

`python -m src.experiments simulate --mixed` 用相同的分配器、事件接口和 SQL 生成演示。首开日期为虚构时间。耗时含参与者差异、复杂度、顺序与随机噪声。B 以 90% 概率打开建议，打开后的复杂和简单案例耗时分别乘以 0.76 和 0.97，再加 3 秒。假设查看后正确概率 92%，其余 90%。这是检验统计逻辑的输入假设。不同于真实效果测量。

## 4. 比较调查流程和可选真实模型

```powershell
& $py -m src.experiments agent
& $py -m pip install -e ".[llm]"
# 以下两条任选其一。云端会消耗额度，本地需要已经运行的兼容服务。
& $py -m src.experiments agent --provider openai --limit 1
& $py -m src.experiments agent --provider ollama --limit 1
```

`openai` 选择兼容 SDK。若使用 DeepSeek，保留自己 `.env` 中的 `OPENAI_API_KEY`、`OPENAI_BASE_URL=https://api.deepseek.com` 和账户可用的 `LLM_MODEL`。不需要本地下载 DeepSeek。`ollama` 使用 `http://127.0.0.1:11434/v1` 和本地占位密钥，模型可由 `OLLAMA_MODEL` 指定。不会向本地服务转发云端密钥。

真实模式默认只跑一个案例，同案三种流程总计最多 8 次请求。先检查费用和结构化输出。需要真人模型组时显式设置 `--limit 40`，完整对照用 `--limit 100`。每个已完成的案例与策略单独缓存。401、402、403、429 中止批次，不自动重试。402 时检查服务商余额。估算费用需填写输入、输出每百万 token 单价，未知时留空。按价目表估算与账单可能有差异。

| Strategy | Evidence | Maximum model calls per case |
|---|---|---:|
| single_shot | 已给交易、历史和政策，一次生成 | 1 |
| fixed_workflow | 固定查询全部五项证据，一次生成 | 1 |
| bounded_agent | 每次只选一个允许的只读工具，观察结果后继续，最多五个工具 | 6 |

三组使用同一模型、结构化输出要求和同一批合成案例。单次基线信息较少，固定与动态的比较更能区分路径选择。预设 30 个高风险、20 个正常预警、25 个网络异常、15 个资料缺失或冲突、10 个工具拒绝或超时。40 个用于试点、20 个开发、40 个独立留出。参考答案源自场景设计，不向模型传入分类、标签或推荐行动。

验证出处时逐项匹配工具返回的键、值和类型。成功还要求参考行动正确、尝试必要工具、覆盖可用来源、正确标注缺失和冲突。不可得证据会降低覆盖率，正确转人工可算成功。格式错误保留在分母并转复核。只有通过结构和来源检查的建议才能进入真人工作台，建议仍可能出错。分流只依据初筛信息。低风险且低于 20 万转人工，其余高风险、大额或转账使用动态流程，其余用固定流程。比较留出集上共同自动处理的样本，单列转人工量。

## 5. SQL、成本与迭代

[表结构](../sql/schema.sql)将分配、曝光、行为、提交、工具、模型用量和汇总分开保存。`review_facts` 先按任务聚合事件再左连接，未提交保留空值。数据库在本地，分享时仅使用脱敏汇总。

| File | Purpose |
|---|---|
| [balance.sql](../sql/balance.sql) · [funnel.sql](../sql/funnel.sql) | 分流、曝光、查看与提交 |
| [metrics.sql](../sql/metrics.sql) · [daily.sql](../sql/daily.sql) | 组间质量和按首开日期的趋势 |
| [segments.sql](../sql/segments.sql) · [overrides.sql](../sql/overrides.sql) | 分层与改判 |
| [cost.sql](../sql/cost.sql) · [roi.sql](../sql/roi.sql) | 先聚合工具和请求再计算开销，另按参数测算产能 |

`simulation.json` 和 `ab_*.csv` 可直接复核演示。`agent_*_cost_all_cached.csv` 覆盖当前缓存的全部请求，`agent_*.json` 描述本次选择的样本。`replay.json` 包含数据指纹、切分、队列结果和区间。

成本页允许改变月量、时薪、辅助单价、质检单价、固定成本和风险变化。月净价值 = 节省秒数 × 月量 × 时薪 / 3600 − 增量费用 + 风险净改善。ROI 分母为增量费用，零费用时留空。把未观测的风险改善设为零只用于基准情景。使用者应同时测试额外损失情景。
