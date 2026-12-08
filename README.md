# multi-agent-demo — 多智能体协作开发助手（最小可跑实现）

用户提一个开发任务，多个 Agent 分工协作完成：**Supervisor**（LangGraph StateGraph 条件路由）→ **Planner**（拆成 JSON 结构化子任务）→ **Coder**（受限沙箱里写代码、跑测试）→ **Reviewer**（审 diff，打回最多 3 轮）→ **人工审批中断**（合并 / 执行沙箱外命令前停下等人批准）。工具以 MCP 风格封装（文件读写、命令执行、跑测试），FastAPI 提供 HTTP + SSE 接口；动作与观测记成不可变事件（SQLite append-only），可回放。

这是**用户自己的个人项目最小实现**，代码全部按设计手写，没有照抄任何开源项目的代码。架构思路参考了 MetaGPT（SOP + 结构化产物）、OpenHands（事件流 + 沙箱）、ChatDev（Reviewer 打回）和 LangGraph Supervisor 模式——只借模式，不借代码。

## 与视频项目的区别

不要把本 demo 和 B 站视频 BV1EZ7p6CE8h（UP 主“海云日记”）里讲的项目混淆：

| | 视频里的项目 | 本 demo |
|---|---|---|
| 是什么 | 面向 B2B 招投标公告的**检索 Agent**（RAG） | 面向开发任务的**多智能体协作开发助手** |
| 核心 | 混合召回：BM25 + bge-m3 双路召回 → RRF 融合 → BGE-Reranker 精排；专名词典；评测看 Recall@5 | 多智能体编排：Supervisor 路由 + Planner 拆任务 + Coder 沙箱写代码跑测试 + Reviewer 打回；评测看任务成功率 / 轮次 / 耗时 |
| 技术栈 | FastAPI + LangGraph + Elasticsearch（BM25）+ pgvector + bge-m3 + Reranker + Redis | Python + FastAPI + LangGraph + MCP 风格工具 + 进程级沙箱 + SQLite 事件流 |
| 归属 | 视频 UP 主辅导的学员项目，不是用户的项目 | 用户自己的个人项目（简历第 1 个项目），进行中 |

视频项目讲的是“检索做得准”，本 demo 讲的是“多个 Agent 协作把代码改对”。两者都用了 LangGraph，但解决的问题、架构和评测指标完全不同。

## 架构

```
POST /v1/tasks ──► Supervisor ──► Planner ──► Coder ──► Reviewer ──┐
                      ▲              │            │           │    │
                      └──────────────┴────────────┴── 打回（≤3轮）┘
                      │
                      └──► 人工审批中断（interrupt）──► 批准 / 拒绝
事件流：每个动作/观测 → SQLite append-only 事件表 → SSE 推送到前端
```

目录结构：

```
app/
  main.py            FastAPI：HTTP + SSE，任务创建/查询/审批
  graph.py           LangGraph StateGraph + 人工审批中断点
  state.py           共享 AgentState
  llm.py             LLM 可插拔接口：MockLLM / OpenAILLM
  repair.py          Mock 的确定性代码编辑引擎（变异修复/函数合成/测试生成）
  sandbox.py         受限沙箱：工作目录隔离、命令白名单、超时熔断、网络命名空间
  events.py          SQLite append-only 事件流 + SSE 订阅
  agents/            planner / coder / reviewer / supervisor 节点
  tools/mcp_tools.py MCP 风格工具：read_file / write_file / list_files / run_command / run_tests
eval/
  tasks.yaml         12 条评测任务（修 bug / 加接口 / 写测试，各 4 条）
  run_eval.py        评测运行器（独立验证、写 results JSON）
  results/           实测输出：results-<时间>.json、latest.json、e2e-task.json、e2e-sse.log
tests/               单元 + 端到端测试
static/index.html    最小 SSE 演示页
```

## 安装与运行（3 条命令）

```bash
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt
.venv/bin/python -m pytest tests/ -q        # 单元 + 端到端测试
.venv/bin/uvicorn app.main:app --port 8000  # 启动 API，打开 http://127.0.0.1:8000
```

Python 3.10+ 可跑（本机验证：Python 3.12）。不需要任何 API key，默认离线可跑。

## 调 API

```bash
# 1. 提交一个开发任务（带初始文件；auto_approve=false 时会在审批点停下）
curl -s -X POST http://127.0.0.1:8000/v1/tasks -H 'Content-Type: application/json' -d '{
  "description": "calc.py 里的 add(a, b) 返回了 a - b，导致 add(2, 3) 得到 -1。修复它，让 add 返回两数之和。",
  "files": {
    "calc.py": "def add(a, b):\n    return a - b\n",
    "test_calc.py": "from calc import add\n\n\ndef test_add():\n    assert add(2, 3) == 5\n"
  },
  "auto_approve": false
}'
# → {"task_id": "cdf7717601c1", "status": "running"}

# 2. 看执行过程（SSE，先回放已有事件，再实时推送）
curl -N http://127.0.0.1:8000/v1/tasks/cdf7717601c1/events

# 3. 查任务状态 / diff / 测试结果
curl -s http://127.0.0.1:8000/v1/tasks/cdf7717601c1

# 4. 人工审批：批准后才继续（拒绝则结束）
curl -s -X POST http://127.0.0.1:8000/v1/tasks/cdf7717601c1/approve \
  -H 'Content-Type: application/json' -d '{"decision": "approved"}'
```

浏览器打开 http://127.0.0.1:8000 有最小演示页（提交任务 + SSE 实时展示）。

## LLM 两种模式

| 模式 | 怎么开 | 行为 |
|---|---|---|
| **Mock（默认）** | 什么都不用配 | 确定性本地引擎：变异修复（AST 单 token 变异 + pytest 验证）、函数合成（本地小函数注册表 / 按测试断言合成 FastAPI 路由）、测试生成（从任务描述的例子生成 pytest）。**它真的改代码、真的跑测试**，不是打印假日志。但它只能做注册表 / 变异覆盖范围内的任务，通用开发任务需要真实模型。Token 记为 0——因为根本没有模型调用，不要误读成“免费调用了大模型”。 |
| **OpenAI 兼容** | `OPENAI_API_KEY=... LLM_MODE=openai [LLM_BASE_URL=...] [LLM_MODEL=...]` | 真实模型调用，Planner / Coder / Reviewer 都走 prompt + JSON 结构化输出，Token 用量取自 API 返回的 usage。Coder 的改动同样经沙箱 + pytest 验证，不通过就把失败输出喂回模型重试（最多 3 次）。 |

## 评测

```bash
.venv/bin/python eval/run_eval.py            # 全部 12 条
.venv/bin/python eval/run_eval.py --only fix-add   # 只跑一条
```

评测集 `eval/tasks.yaml`：12 条任务，修 bug / 加接口 / 写测试各 4 条。每条有任务描述、初始代码、测试标准（pytest 断言）。评测运行器用 `auto_approve=True` 跑图，跑完**独立验证**（在沙箱里重跑 pytest、清点收集到的测试数），不采信 Agent 自己的说法；结果写进 `eval/results/`。

### 实测数字（2026-12-08，Mock 模式，`eval/results/results-20261208-180321.json`）

| 任务 | 类别 | 结果 | 耗时 | 评审轮次 |
|---|---|---|---|---|
| fix-add | 修 bug | ✅ | 8.37s | 0 |
| fix-average | 修 bug | ✅ | 21.03s | 0 |
| fix-find-max | 修 bug | ✅ | 9.70s | 0 |
| fix-count-vowels | 修 bug | ✅ | 10.06s | 0 |
| feat-clamp | 加接口 | ✅ | 6.31s | 0 |
| feat-is-prime | 加接口 | ✅ | 4.71s | 0 |
| feat-gcd | 加接口 | ✅ | 4.75s | 0 |
| feat-health-endpoint | 加接口 | ✅ | 6.82s | 0 |
| tests-calc | 写测试 | ✅ | 4.58s | 0 |
| tests-prime | 写测试 | ✅ | 4.01s | 0 |
| tests-stack | 写测试 | ✅ | 3.18s | 0 |
| tests-string | 写测试 | ✅ | 3.28s | 0 |

- **成功率：12/12 = 100%**；**平均评审轮次：0.0**（全部一次评审通过，无打回）；**平均耗时：7.23s/条**；**Token：0**（Mock 模式，无模型调用）。
- **失败任务：无。**（但 100% 只在“Mock 能力范围内的 12 条小任务”这个口径下成立，见局限。）
- 实际产生的修复是真实的，例如 `fix-average` 把 `sum(xs) / (len(xs) + 1)` 改成 `sum(xs) / (len(xs))`，`fix-count-vowels` 把 `range(len(s) - 1)` 改成 `range(len(s))`，`feat-health-endpoint` 按测试断言合成了 `@app.get("/health")` 路由。

## 已知局限（诚实标注）

1. **Mock 的 100% 不代表通用能力。** 评测任务是按 Mock 引擎的能力边界设计的（单 token 变异可修的 bug、注册表里的小函数、例子驱动的测试生成）。换成没见过的 bug 类型或注册表外的函数，Mock 会如实失败（单元测试里就有一条 `return 42` 的不可修复用例，跑满变异上限后认失败，走满 3 轮打回进 `needs_human`）。通用任务请接真实模型。
2. **变异修复以测试为唯一标准，可能过拟合。** 只要测试全过就采纳，修复在语义上可能等价但风格别扭（引擎会对 `len(xs) * 1`、`len(s) - 0` 这类恒等式残留做一次自动清理，但不能保证每次都干净）。这正是 Reviewer + 人工审批存在的意义。
3. **沙箱是进程级，不是 Docker。** 本机没有 Docker，所以沙箱 = 工作目录隔离 + 命令白名单（python/pytest）+ 超时熔断 + 网络命名空间（`unshare -n`，本机内核支持；不支持时降级为普通执行并记录）。它防不住有意的内核级逃逸，生产用请换成 Docker Runtime。
4. **Mock 的 Reviewer 是确定性检查**（diff 非空、测试通过、语法合法），不是语义评审；真实语义评审需要 LLM 模式。
5. **单进程内存态任务表**：任务状态存在内存字典里，重启 API 会丢；事件日志在 SQLite 里，是持久的，可回放。
6. **评测平均耗时含沙箱 pytest 冷启动**：每条任务的耗时里 pytest 每次调用都要起解释器，`fix-average` 21s 是因为变异搜索试了较多候选才命中。

## 参考与致谢

架构模式参考（只借思路，未用其代码）：MetaGPT（SOP + 结构化产物）、ChatDev（Reviewer 打回）、OpenHands（事件流 + 沙箱）、LangGraph 官方 Supervisor 模式。许可证见 [LICENSE](LICENSE)（MIT）。
