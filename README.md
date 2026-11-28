# Agentic RAG 诊断与优化平台（qa-diagnostics）

面向技术文档问答的 RAG 系统：混合检索 + 可溯源引用 + 诊断 Agent。
主语料为 HTTPX 0.28.1 官方文档（8 篇、63 个片段），问题为中文；另有一份中文劳动社保法规语料
（14 部、751 个片段），用环境变量 `RAG_CORPUS=cnlaw` 切换，见下文"中文语料"一节。

![demo：带引用的回答、证据不足时拒答、查看运行记录](docs/demo.gif)

第 2 题大模型本身知道答案，但语料里没有 HTTP/2 的文档，系统拒答而不是凭记忆回答；
第 3 条命令展示的运行记录，就是诊断 Agent 读取的输入。

## 架构

```
            ┌───────────────┐   enhanced 模式    ┌──────────────────┐
 question ─▶│ query_planner │──── 拆成 2~3 个 ───▶│  子问题逐个检索   │
            └──────┬────────┘     子问题          └────────┬─────────┘
                   │ fast 模式                             │ round-robin 合并
                   ▼                                       ▼
   ┌─────────────────────────── hybrid_retrieval ───────────────────────────┐
   │ BGE-M3 稠密向量 ─┐                                                     │
   │                  ├─ 加权 RRF 融合 ─▶ (可选) bge-reranker-v2-m3 精排 ─▶ Top-K │
   │ BM25(中英分词) ──┘                                                     │
   └────────────────────────────────────────────────────────────────────────┘
                   │
                   ▼
   rag_chat.RAGApp ── DeepSeek 生成 JSON 答案 ── 引用校验（quote 必须是原文连续片段）
                   │
                   ▼ 每次运行写入 reports/chat-*.json（完整 trace）
   rag_api (FastAPI)  /ask  /search  /runs/{run_id}  /health
                   │
                   ▼
   DeerFlow 扩展 qa_diagnostics：get_run_trace + search_knowledge 工具
   → 诊断 Agent 读取历史 trace、补充检索、归类失败原因、给出修正答案
```

## 检索消融实验

所有数字由 `uv run ablation.py` 离线跑出（Apple M 系列 MPS，Top-5，检索延迟不含网络与大模型）。
混合检索参数**只在 dev 上调**（`tune_hybrid.py`），test 只用于最终报告。

**Test（35 题，可回答 32 题，未参与调参）**——报告：`reports/ablation-test-*.md`

| 方案 | Hit@1 | Recall@5 | MRR@5 | nDCG@5 | P95 延迟 | 拒答 AUROC |
|---|---|---|---|---|---|---|
| dense（BGE-M3） | 96.9% | 100.0% | 0.984 | 0.983 | 14 ms | 0.875 |
| bm25 | 53.1% | 56.2% | 0.547 | 0.546 | <1 ms | 0.677 |
| hybrid_naive（RRF 等权、不过滤） | 81.2% | 89.1% | 0.852 | 0.854 | 14 ms | 0.656 |
| hybrid（加权 RRF + 高频词过滤） | 96.9% | 100.0% | 0.975 | 0.976 | 14 ms | 0.714 |
| dense_rerank / hybrid_rerank | 90.6% | 100.0% | 0.953 | 0.963 | 2.4 s | 0.958 |

**全部 89 题（含 dev，hybrid 参数在 dev 上选出，仅作参考）**——报告：`reports/ablation-all-*.md`

| 方案 | Hit@1 | Recall@5 | Complete@5 | MRR@5 | P95 延迟 | 拒答 AUROC |
|---|---|---|---|---|---|---|
| dense | 84.0% | 95.1% | 93.8% | 0.887 | 15 ms | 0.779 |
| hybrid_naive | 74.1% | 85.8% | 84.0% | 0.794 | 14 ms | 0.662 |
| hybrid | 87.7% | 96.3% | 95.1% | 0.911 | 14 ms | 0.756 |
| hybrid_rerank | 88.9% | 96.3% | 96.3% | 0.918 | 2.5 s | 0.884 |

### 结论（只写数据支持的部分）

1. **朴素混合检索反而变差**：问题是中文、文档是英文，BM25 只能靠问题里的 API 名命中；
   而 `httpx` 一词出现在 54/63 个片段中，等权 RRF 把这类噪声排名带进来，test 上 Recall@5 从 100% 掉到 89.1%。
2. **修复方式**：忽略出现在 10% 以上片段中的查询词（BM25 无有效词时自动退化为纯向量），BM25 权重 0.3。
   修复后 keyword 类题目在全集上 Recall@5 从 94.4% 提到 100%，其他题型不再受损。
3. **在这个规模上，混合检索相对纯向量没有显著提升**：test 上二者持平（dense 已饱和），全集上的差距只有 1～2 道题。
4. **Rerank 的价值在拒答而不在排序**：Cross-encoder 分数区分"可回答/不可回答"的 AUROC 从 0.78 提到 0.88（全集），
   但 test 上 Hit@1 反而下降，且每次查询多 2.4 s；拒答结论的不可回答样本只有 8 道，证据有限。
5. **瓶颈是评测集难度**：63 个片段的语料上 dense 已接近上限。后来换成 751 个片段的中文法规语料，
   dense 仍接近上限（test Recall@5 95.7%），说明瓶颈在大模型照着原文出题的方式，而不在语料规模（见"中文语料"一节）。


## 端到端答案评测

`evaluate_answers.py` 对每道题跑完整问答流程，再按下文指标打分。

### 实测结果（全部 89 题，可回答 81 / 不可回答 8；生成与裁判均为 deepseek-flash）

两次完整运行：**基线** `reports/answer-eval-all-20261108-180131.md`，
**修复后** `reports/answer-eval-all-20261108-203229.md`（修复内容见下文"诊断 → 修复 → 再测"）。

| 配置 | 答案准确率 基线 → 修复后 | pipeline_error | 误拒率 | 拒答正确率 | 引用覆盖率 | P95 延迟 | 平均输入 Token |
|---|---|---|---|---|---|---|---|
| dense:fast | 88.9% → **95.1%** | 6 → 1 | 1.2% → 1.2% | 100% | 90.1% → 95.1% | 2.8 → 3.9 s | 1782 → 2094 |
| hybrid:fast | 88.9% → **93.8%** | 5 → 1 | 1.2% → 1.2% | 100% | 92.6% → 95.1% | 3.1 → 3.7 s | 1872 → 2157 |
| hybrid:enhanced | 91.4% → **96.3%** | 4 → 0 | 2.5% → 1.2% | 100% | 95.1% → 96.3% | 4.9 → 5.3 s | 2248 → 2507 |

修复后的失败归因：

| 配置 | retrieval_miss | generation_error | over_abstention | hallucination | pipeline_error |
|---|---|---|---|---|---|
| dense:fast | 3 | 0 | 0 | 0 | 1 |
| hybrid:fast | 3 | 0 | 1 | 0 | 1 |
| hybrid:enhanced | 2 | 0 | 1 | 0 | 0 |

### 诊断 → 修复 → 再测

**诊断**：基线的 15 个 `pipeline_error` 标注证据**全部已在模型输入中**，失败都发生在引用校验——
8 个漏掉 `citations` 字段（正文却有 `[S1]` 标记），6 个 quote 不是原文连续片段
（典型：模型去掉了 Markdown 链接 `[文字](url)` 的语法），1 个正文标记与 citations 不一致。
检索未召回每种配置只有 2～3 道——瓶颈在生成格式，不在检索。

**三项修复，分开看效果**（267 次运行中首次生成未通过校验的次数）：

| 修复 | 基线 | 修复后 | 结论 |
|---|---|---|---|
| quote 比对前抹平 Markdown 排版（链接、反引号、空白），其他改动仍判失败 | 6 | 2 | **有效**。离线复算：基线 8 条非原文引用中 6 条只是排版差异；剩下 2 条是模型把代码提示符 `...` 改成了 `>>>`，仍判失败 |
| 提示词要求"必须始终包含 citations 字段" | 8 | **25** | **反效果**。漏字段反而增至约 3 倍，原因未查明，下一步应回退这条规则并用 `--no-repair` 单独验证 |
| 校验失败时把错误交还模型，重试 1 次 | — | 27 次触发，26 次修复成功 | **主要收益来源**；代价是平均输入 Token +12%～18%（含提示词变长），P95 延迟 +0.4～1.1 s |

**注意**：

1. 每种配置各只跑了一次，存在运行间波动（例如 dense:fast 的 S05、hybrid:fast 的 S12 基线答对、修复后出错）；
   n=81 时准确率差 1 题约 1.2 个百分点，三种配置之间的差距仍不显著。
2. hybrid:fast 的 S12 是模型输出了非法 JSON，目前自我修正只覆盖引用校验失败，不覆盖 JSON 解析失败。
3. 不可回答题 8/8 正确拒答、无幻觉，但样本只有 8 道。
4. 裁判与生成同模型，存在自评偏差；人工盲评一致率待补（见下文）。

### 指标定义


| 指标 | 怎么算 | 依赖裁判？ |
|---|---|---|
| 答案准确率 | 可回答题中裁判判为 `correct` 的比例；`partially_correct` 单列，不算对 | 是 |
| 引用精确率 / 覆盖率 | 被引用片段属于标注证据的比例 / 证据组被引用的比例 | 否 |
| 拒答正确率 / 误拒率 | 不可回答题返回 `insufficient_evidence` 的比例 / 可回答题被拒的比例 | 否 |
| 证据进入输入 | 模型实际看到的 sources 是否覆盖全部证据组 | 否 |
| P50 / P95 延迟、Token、单次成本 | 含规划、检索、生成；价格通过参数传入 | 否 |

**失败归因**（用标注证据机械判断，衔接诊断 Agent）：

- `retrieval_miss`：答错或拒答，且输入中缺少标注证据 → 召回问题
- `generation_error`：证据已在输入中，回答仍错误或不完整 → 生成问题
- `over_abstention`：证据已在输入中，模型却拒答
- `hallucination`：语料里没有答案，模型却作答
- `pipeline_error`：任一阶段报错，包括模型输出不符合 JSON / 引用校验

每道失败题都记录 `run_id`，可直接 `uv run diagnose_run.py <run_id>` 交给诊断 Agent，再对比诊断 Agent 的归类与上面的规则归类。

**裁判可靠性**：裁判默认与生成模型相同（DeepSeek），存在自评偏差，可用 `--judge-model` 换模型。
每次运行会导出 50 条**盲评**抽检表（CSV 不含裁判结论），人工填写后运行 `agree` 子命令，
得到三分类一致率、Cohen's κ 和逐条不一致清单。

```bash
DEEPSEEK_API_KEY=... uv run evaluate_answers.py run --split test --limit 5     # 先试跑
DEEPSEEK_API_KEY=... uv run evaluate_answers.py run --split all \
    --configs dense:fast hybrid:fast hybrid:enhanced \
    --price-input-per-mtok <输入单价> --price-output-per-mtok <输出单价>
uv run evaluate_answers.py run --resume reports/answer-eval-....json          # 中断续跑
uv run evaluate_answers.py agree reports/answer-eval-...-human.csv           # 人工一致率
```

## 诊断 Agent 量化评测

`diagnosis_benchmark.py`：受控故障注入 + 对照组，真值由构造决定，不依赖大模型标注。
同一批 62 条用例跑了两轮（诊断 Agent = DeerFlow lead_agent + deepseek-v4-flash）：
第一轮 `reports/diagnosis-bench-20261109-072114.md`，修复后第二轮 `reports/diagnosis-bench-20261109-072114-v2.md`。

| 用例 | 构造方式 | 数量 |
|---|---|---|
| 对照组 | 原本答对、证据齐全的真实运行，真值 `no_issue` | 15 |
| retrieval_miss 注入 | 从检索候选中剔除一组标注证据 | 20 |
| context_loss 注入 | 检索正常取到证据，拼接模型输入时丢掉它 | 15 |
| 真实失败 | 答案评测里的失败运行，标签来自规则归因（仅参考） | 12 |

标签文件放在 `experiments/`，诊断 Agent 的工具只能读 `reports/` 里的问答记录；脚本扫描每次工具调用参数，
两轮疑似读取标签的诊断均为 0 条。

**结果**

| 指标 | 第一轮 | 第二轮（修复后） |
|---|---|---|
| 主问题分类准确率（受控 50 条，无效输出计为错） | 72.0% | **82.0%** |
| 无效诊断（格式不合规 / 步数超限） | 9 / 5 | **0 / 2** |
| 输出合规率：首次原样 → 提取 JSON → 同线程修正 | 77.4%（无后两步） | 80.6% → 87.1% → **96.8%** |
| 对照组误报（15 条） | 13.3%（2 条，均为无效输出） | **0%** |
| retrieval_miss：修复前答对 → 诊断修正后答对 | 10.0% → 85.0% | 10.0% → 85.0% |
| context_loss：修复前答对 → 诊断修正后答对 | 6.7% → 66.7% | 6.7% → **86.7%** |
| 真实失败：与规则归因一致 / 诊断后最终答对 | 50.0% / 58.3% | 70.0% / 83.3% |
| 引用与工具返回逐字一致 | 89.6% | 95.0% |
| 输入 Token（两轮都有效的 55 条，均值 / 中位数） | 8.8 万 / 8.2 万 | **6.5 万 / 5.2 万** |
| 耗时 P50 / P95；平均工具调用 | 13 s / 16 s；3.2 次 | 11 s / 16 s；2.6 次 |

### 诊断 → 修复 → 再测

第一轮 62 条中 14 条（22.6%）无效，问题不在判断，而在 Agent 没能交出合规结果：

- **9 条格式错误**：5 条多了未定义字段、2 条包了 Markdown 代码围栏、1 条列表超长、1 条前面夹了正文。
- **5 条撞到 LangGraph 100 步上限**：查 DeerFlow 的检查点发现并不是死循环。每轮模型调用要经过约 14 个中间件节点，
  100 步只够约 7 轮；这几条的运行记录里同一段原文重复出现三四次，3 条超过 `read_file` 的 5 万字符上限被截断，
  Agent 只能用 `grep` / `read_file` 分段翻，几轮就把步数用完了。

修复（没有改诊断提示词，也没有调高步数上限——有界执行本身是设计目标）：

1. `trace_view.py`：`/runs` 默认返回精简视图，每段原文只出现一次，模型输入只列片段 ID，原始响应只留结束原因和用量；
   运行记录中位数 25.4k → 10.5k 字符，最大 61k → 18k。`?view=full` 仍可取完整记录。
2. 从输出中提取 JSON 对象（去代码围栏和前后说明），内容不改。
3. 校验失败时在同一线程把错误交还 Agent，重新输出一次。

变化归因（受控 50 条，逐条对比）：**8 条从无效变为分对**，3 条退步（2 条新的步数超限、1 条 context_loss 被判成 retrieval_miss），净 +5 条。
首次原样合规率不计步数超限时基本没变（84.2% → 83.3%），格式上的提升全部来自提取与修正，不是模型自己变好了。

### 剩余问题（只写数据支持的部分）

1. **漏报是稳定的**：两轮都把同样 4 条 retrieval_miss 和 1 条 context_loss 判成 `no_issue`
   （第二轮另有 1 条第一轮格式无效的 context_loss 也判成了 `no_issue`）。其中 3 条注入后原回答仍然正确——
   被剔除的证据有冗余，这 3 条真值本身存疑。只看"注入后原回答确实出错"的用例加对照组，准确率 76.6% → 87.2%（n=47）。
2. **新的步数超限是另一种机制**：2 条都在 10～15 秒内耗尽 100 步。一条前面 3 轮在读一个不存在的源文档
   （`read_file` → `glob` → `ls`），第 7 轮已输出正确的诊断 JSON，但步数在这一轮之后的中间件里用完，结果被丢弃；
   另一条的补充检索结果被 DeerFlow 转存为文件，两次 `grep` 都返回无匹配（原因未确认），再 `ls` / `read_file`，步数耗尽。
   共同点是 Agent 用通用文件工具"探索"，7 轮预算很紧。
3. **成本瓶颈换了位置**：只调用 2 次工具的诊断仍要约 4.9 万输入 Token（3 次模型调用，每次约 1.6 万），
   而精简后的运行记录只有几千 Token。剩下的大头是 DeerFlow 每轮重发的系统提示、工具定义和记忆，不再是运行记录。
4. **用例之间并不完全独立**：DeerFlow 的长期记忆在两轮里都开着，每次诊断都会注入约 8～9k 字符的摘要，
   内容包括之前诊断过的运行 ID 与结论，以及从格式修正提示里学到的"规则"。第二轮 62 条中有 2 条的运行 ID
   出现在注入的记忆里（这 2 条的结论与记忆一致）；按题目主题的影响无法逐条量化。两轮条件一致，
   但严格的独立评测需要关闭记忆重跑——这是下一步。

```bash
DEEPSEEK_API_KEY=... uv run diagnosis_benchmark.py build --answer-report reports/answer-eval-all-....json
DEEPSEEK_API_KEY=... uv run diagnosis_benchmark.py run experiments/diagnosis-bench-<目录>   # 需先启动 rag_api 与 DeerFlow
uv run diagnosis_benchmark.py report experiments/diagnosis-bench-<目录>
```

## 评测集

`retrieval_eval_v2.json`，89 道题，按题型分层切分 dev / test：

| 题型 | 说明 | 数量 |
|---|---|---|
| single_fact | 单一知识点 | 34 |
| keyword | 以 API 名 / 参数名 / 异常名为核心 | 18 |
| multi_intent | 需要 2 块以上独立证据 | 15 |
| paraphrase | 口语化描述，不含技术标识符 | 14 |
| unanswerable | 语料中没有答案（考察拒答） | 8 |

- 每题标注 `evidence_groups`：组内片段互为替代，命中任意一个即算该组找到。
- **review_status**：12 道 `human_verified` 来自 v1 人工校验；77 道 `draft_llm` 由大模型依据语料起草，**尚需人工逐条复核**。
- 评测集与语料通过 `chunks_sha256` 绑定，语料变化时脚本直接报错。

## 中文语料：劳动社保法规

httpx 语料只有 63 个片段，纯向量检索在 test 上 Recall@5 已经 100%，测不出任何改进。
因此新增一份更大、重复规定更多的中文语料，配一套独立的中文评测集，看能否测出检索方案之间的差距。

| 项目 | 内容 |
|---|---|
| 语料 | 14 部劳动、社保、个税、公积金法律法规，按"条"切分：734 条 + 14 段制定与修改记录 + 3 个附录，共 751 个片段（httpx 的 12 倍） |
| 来源 | GitHub 镜像 LawRefBook/Laws，固定 commit；文本以国家法律法规数据库为准，法律法规文本不适用著作权法（第五条） |
| 切分 | section 带法律名称与章节路径（如"中华人民共和国劳动合同法 / 第四章 … / 第三十九条"），多款条文整条保留，附表单独成片段；采集时校验每部法规条号连续 |
| 预期难点 | 不同法规之间有大量重复或相近规定（劳动法与劳动合同法、社会保险法与各条例），BGE-M3 最近邻相似度中位数 0.87 |
| 已知缺口 | 个人所得税法两张税率表在镜像中只有标题与注释 |

**评测集构建**（`build_eval_zh.py`，目标 200 道草稿，过滤与人工复核后不少于 150 道）：

1. 本地按法规分层抽样种子条文，覆盖全部 14 部；多意图题用向量近邻配成"相关但不是同一规定"的条文对。
2. 大模型每个种子出一道题，并判断近邻条文能否单独替代种子条文——判断为能替代的条文进入同一证据组，
   避免把命中重复规定的正确检索误判为漏召回。
3. 规则过滤：指代不清（"本条""上述"）、近似重复题、照抄原文。照抄按问题与种子条文的最长公共连续子串计：
   ≥ 20 字丢弃，12～19 字标记 `partial_copy` 交人工复核（口语题分别是 12 字和 8 字）。按题型分层划分 dev / test。
4. 不可回答题做检索核对：混合检索 + 重排找出最相关的 3 条条文，重排分 ≥ 0.5 标记 `likely_answerable`。
5. 人工抽检（`spotcheck`）：疑似可答的题全部重点复核；其余题按题型分层随机抽 40 道，
   估计整个评测集的准确率。两部分分开统计，因为重点复核的题是特意挑出来的，不能代表整体。
   抽检表逐题给出证据原文、候选等价条文和检索核对结果，用 `apply-review` 写回后自动算出抽检准确率。

**生成结果**（deepseek-flash，173 次调用，输入 15.1 万 / 输出 1.6 万 token）：200 道草稿，规则过滤掉 16 道，
保留 184 道（dev 74 / test 110），全部为 `draft_llm`，等待人工复核。

| 题型 | 草稿 | 过滤后 | 说明 |
|---|---|---|---|
| single_fact | 50 | 42 | 单一条文可以完整回答 |
| numeric | 35 | 30 | 答案含期限、天数、倍数、比例、金额 |
| paraphrase | 35 | 35 | 劳动者 / HR 口吻的情境描述，不用法律术语 |
| keyword | 15 | 13 | 点名法律名称与专有术语 |
| multi_intent | 35 | 34 | 两个子问题，分别由两条不同条文回答 |
| unanswerable | 30 | 30 | 领域内但条文中没有答案（地方标准数额、其他法规、具体案件） |

**构建过程中发现的问题与已知偏差**：

- **照抄阈值一开始定得太严。** 最初规定连续重合 12 字就丢弃，结果 200 道丢了 64 道，只剩 132 道。
  逐条查看重合的片段，12～16 字的大多是机构名、法律名或固定说法，例如"人力资源社会保障行政部门"（12 字）、
  "中华人民共和国个人所得税法"（13 字）、"用人单位与劳动者建立劳动关系"（14 字），并不是照抄；
  20 字以上才是整句照搬，例如"用人单位自用工之日起超过一个月不满一年未与劳动者订立书面劳动合同的"（33 字）。
  因此改成两档：≥ 20 字丢弃（12 道），12～19 字保留，但标记给人工复核（52 道）。
- **大模型出的"不可回答题"有相当一部分其实能答。** 出不可回答题时，大模型只看到法规目录，看不到条文。
  检索核对后，30 道里有 15 道重排分 ≥ 0.5。例如"累计工作满 12 年有几天年休假"（年休假条例第三条：10 天，重排分 0.98）、
  "仲裁委员会受理后多少日内作出裁决"（劳动争议调解仲裁法第四十三条：45 日，0.997）。
  真正依赖地方标准的题（"2024 年上海市最低工资"）重排分都低于 0.3。最终有几道需要删除，以人工复核结果为准。
- 已知偏差：single_fact 与 keyword 题大多带有法律名称（"根据《劳动合同法》……"），比真实用户的提问更容易检索；
  删掉"其实能答"的题之后，剩下的不可回答题集中在"某市某年的具体数额"这一种。

### 检索实验结果

混合检索参数只在 dev 上调（`reports/cnlaw-tune-dev-*.md`），test 只用于最终报告（`reports/cnlaw-ablation-test-*.md`）。
评测集是上面那份未经人工复核的草稿，以下结论以此为前提。

**dev（62 道可回答题）**：纯向量检索 Recall@5 99.2%；网格搜索的 15 组混合检索参数，最好的一组只有 96.8%，
全部低于纯向量。因此法规语料的问答服务默认改用纯向量检索（`corpus_config.py` 中的 `default_retrieval_method`）。

**test（92 道可回答题，未参与调参）**：

| 方案 | Hit@1 | Recall@5 | Complete@5 | MRR@5 | P50 延迟 | P95 延迟 | 口语化题 Recall@5 |
|---|---|---|---|---|---|---|---|
| dense（BGE-M3） | 91.3% | 95.7% | 94.6% | 0.937 | 15 ms | 18 ms | 90.5% |
| bm25（jieba 分词） | 68.5% | 84.8% | 81.5% | 0.775 | <1 ms | 1 ms | 57.1% |
| hybrid_naive（RRF 等权、不过滤） | 84.8% | 94.6% | 93.5% | 0.896 | 16 ms | 19 ms | 81.0% |
| hybrid（dev 调参） | 87.0% | 94.0% | 93.5% | 0.906 | 16 ms | 18 ms | 81.0% |
| dense_rerank / hybrid_rerank | 91.3% | 97.3% | 96.7% | 0.941 | 541 ms | 1.2 s | 90.5% |

**结论（只写数据支持的部分）**：

1. **语料大了 12 倍，纯向量检索仍接近上限**（dev 99.2%，test 95.7%），没有测出明显的改进空间。
   瓶颈不在语料规模，而在出题方式：题目是大模型照着条文生成的，语义和条文高度一致，向量检索天然占优。
   要拉开差距，需要真实用户问题，或者更间接的提问方式。
2. **在中文法规上融合 BM25 是负收益**：test 上 Hit@1 从 91.3% 降到 87.0%，Recall@5 从 95.7% 降到 94.0%。
   差距集中在口语化题：劳动者的说法和法条用词差别很大（"干活拿钱的纠纷"对"劳动报酬争议"），BM25 只召回 57.1%；
   RRF 融合时，两路检索都排得靠前的无关条文会把只有向量检索排对的条文挤出前 5，口语化题从 90.5% 降到 81.0%。
   这和 httpx 上的结论不同（httpx 上修好高频词问题后，混合检索与纯向量持平）：要不要开混合检索得按语料实测，不能默认开。
3. **重排的收益很小**：找回 3 道（M05、M34 都是多意图题的第二个子问题，F35 见下条），又丢了 1 道（M11），
   净多 2 道，P50 延迟从 15 ms 涨到 541 ms。92 道题差 2 道不足以下结论，所以默认不开。
4. **漏检分析**：dense 没找全证据的 5 道里，F35 不是检索错误。dense 排第一的劳动合同法第三十七条同样写明
   "试用期内提前三日通知"，能完整回答，但它不在出题时给出的 3 条等价候选里，属于证据组漏标。
   P03 类似：dense 检到的劳动法第七十七条（劳动争议可以申请调解、仲裁）能回答一部分，但出题模型判它不能替代。
   真正的检索错误是 P01（口语化题）、M05 和 M34（多意图题的第二个子问题）。
   等价证据的标注质量，是这套评测集的主要误差来源之一。
5. **拒答 AUROC 暂不报告**：test 的 18 道不可回答题里，有 10 道被检索核对标为疑似可答，复核前算出的 AUROC 没有意义。
   也不能直接剔除这 10 道再算：它们本来就是按重排分挑出来的，剔除后重排方案的 AUROC 会虚高。

切换语料只需要环境变量，其余脚本不变（不设置时默认 httpx，提示词逐字不变，已有实验数字依然有效）：

```bash
uv run ingest_laws.py                                   # 采集并切分
uv run build_eval_zh.py seeds                           # 抽样种子（本地）
DEEPSEEK_API_KEY=... uv run build_eval_zh.py generate   # 出题 + 过滤 + 导出复核表
uv run build_eval_zh.py finalize                        # 只重跑过滤、检索核对与复核表（本地，不调 API）
uv run build_eval_zh.py spotcheck --include U19         # 导出抽检表：重点复核 16 道 + 随机 40 道
uv run build_eval_zh.py apply-review reports/eval-zh-spotcheck.csv
RAG_CORPUS=cnlaw uv run tune_hybrid.py                  # 在 dev 上调混合检索参数
RAG_CORPUS=cnlaw uv run ablation.py --split test        # 检索消融
```

## 快速开始

```bash
uv run ablation.py                  # 离线检索消融，不需要 API Key
uv run tune_hybrid.py               # 只在 dev 上搜索混合检索参数
uv run --no-project --python 3.12 --with-requirements requirements-test.txt pytest -q tests   # 单元测试（与 CI 相同）
DEEPSEEK_API_KEY=... uv run rag_api.py               # 启动问答服务（httpx 默认 hybrid，法规语料默认 dense）
RAG_RETRIEVAL_METHOD=hybrid_rerank uv run rag_api.py # 启用精排
python demo_client.py ask "HTTPX 默认会跟随重定向吗？"   # 命令行提问（只用标准库）
python demo_client.py trace <run_id>                  # 查看一次问答的运行记录
```

### 用 Docker 运行

```bash
read -s "DEEPSEEK_API_KEY?DeepSeek API Key: " && export DEEPSEEK_API_KEY   # zsh；Key 只放在环境变量里
docker compose up --build                        # 服务地址 http://127.0.0.1:8002
RAG_CORPUS=cnlaw docker compose up               # 切换到中文法规语料
curl -s http://127.0.0.1:8002/health
```

- 镜像只装 CPU 版 torch。模型权重不打进镜像，而是从宿主机的 `~/.cache/huggingface` 只读挂载，容器内不联网下载；
  所以要先在本机跑过一次任意检索脚本（例如 `uv run ablation.py`），把 BGE-M3 下载到缓存。
- 向量索引在容器首次启动时生成，存进命名卷 `corpus-data`，重启后复用；每次问答的 trace 写回宿主机的 `reports/`。
  本机实测（Apple M 系列，Docker 分配 8GB 内存）：镜像 1.9GB；首次启动到健康检查通过，httpx 约 35 秒，
  法规语料约 65 秒（含在 CPU 上为 751 个片段生成索引）。
- 端口只映射到宿主机的 127.0.0.1。没有设置 `DEEPSEEK_API_KEY` 时，服务启动会直接报错退出。

**CI**：`.github/workflows/tests.yml` 在每次 push 和 PR 时运行全部单元测试，不需要模型和 API Key。

## 文件说明

| 文件 | 作用 |
|---|---|
| `ingest_documents.py` | 下载文档，按 Markdown 标题切分（不切断代码块），生成带版本哈希的语料快照 |
| `ingest_laws.py` | 采集劳动社保法规，按"条"切分，校验条号连续 |
| `corpus_config.py` | 语料切换（环境变量 `RAG_CORPUS`）与按语料的评测集、检索参数、提示词用语 |
| `build_eval_zh.py` | 中文评测集构建：分层抽样种子、大模型出题、规则过滤、人工复核回写 |
| `semantic_search.py` | BGE-M3 编码与向量缓存（元数据不一致时自动重建） |
| `hybrid_retrieval.py` | BM25、RRF、Cross-encoder 精排、统一检索入口 |
| `retrieval_metrics.py` | Hit@1、Recall@K、Complete@K、MRR、nDCG、拒答 AUROC |
| `ablation.py` / `tune_hybrid.py` | 消融实验 / dev 调参 |
| `evaluate_answers.py` | 端到端答案评测：LLM 裁判、引用指标、拒答、失败归因、自我修正统计、人工抽检一致率 |
| `llm_http.py` | 带总时限的大模型调用（防止服务端保活空行导致请求挂死） |
| `query_planner.py` / `retrieval_modes.py` | 多意图拆解与 enhanced 检索 |
| `rag_chat.py` / `rag_api.py` | 问答主流程与 FastAPI 服务 |
| `retrieval_experiment.py` / `diagnose_run.py` | 故障注入实验 / 调用诊断 Agent 并机械核验 |
| `trace_view.py` | 供诊断 Agent 读取的精简运行记录（每段原文只出现一次） |
| `diagnosis_benchmark.py` | 诊断 Agent 量化评测：故障注入、对照组、分类准确率、修复率、误报率 |
| `qa_diagnostics/` | DeerFlow 扩展：诊断 Agent 的工具 |
| `demo_client.py` | 命令行客户端：提问、查看运行记录（只用标准库） |
| `Dockerfile` / `docker-compose.yml` / `docker/requirements.txt` | 问答服务镜像（CPU 版 torch，模型挂载宿主机缓存）与一键启动 |
| `.github/workflows/tests.yml` / `requirements-test.txt` | CI：每次 push / PR 运行单元测试 |
