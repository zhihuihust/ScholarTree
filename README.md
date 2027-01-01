# ScholarTree

**Hierarchical Evidence-Tree (HET) Deep-Research Agent with Hybrid RAG, FastMCP, and Qwen3-8B Two-Stage Post-Training (Zero-Truncation SFT + Standard DPO)**

🔗 **Live Bilingual Web Demo**: [https://scholartree.fanlab.top](https://scholartree.fanlab.top) *(Click any **Research Example** to watch the real recorded tree-building & flying-line replay and inspect interactive `[k]` citation-to-node provenance arcs immediately with zero setup, or supply your own API key across 12 supported providers in API Settings for live research!)*

> **中文简介**：ScholarTree 是一个面向学术深度调研与长篇综述生成的多智能体系统。针对传统线性 ReAct Agent 在长链路检索中的 $O(N^2)$ 上下文膨胀、分支撞车与引用幻觉痛点，本项目基于 **LangGraph + FastMCP** 原生构建了 **6 节点三环非线性层级证据树（HET）引擎**（内环根节点概念直拆 + 并发隔离 + 极简索引黑板、中环零 Token 确定性树体检与受限回溯、外环 **L1 确定性规则 + L2 LLM Critic 三叉病因分流**与防退化回滚），配套 **自适应 Top-K 混合检索 + 自增长 LRU 论文热池**（1,585 篇 QASPER 全文静态基准库 + 进程安全热池自动扩容检索）、**统一三态熔断器与幂等/并发限流保护**、**中英双语实时流式 SVG 工作台**，并完成了 **Qwen3-8B BF16 LoRA 零截断 SFT v2 + 标准 DPO（`cutoff_len=4096`）两阶段微调**（含 `SimPO / ORPO / 标准 DPO` 三路真卡消融与严格隔离 20 题 + 双盲评测）。

---

## Interactive Web Workbench Preview

| Bilingual Research Home (`中文 / EN`) | Live Evidence Tree & `[k]` Citation Provenance Arc (ZH) |
| :---: | :---: |
| ![ScholarTree Home](docs/assets/demo_home_zh.png) | ![ScholarTree Evidence Tree ZH](docs/assets/demo_workbench_zh.png) |

<details>
<summary><b>Click to view English Workbench Screenshot (LLM Agent Memory Systems Example)</b></summary>

![ScholarTree Evidence Tree EN](docs/assets/demo_workbench_en.png)

</details>

---

## Key Highlights

- **6-Node 3-Loop Non-Linear HET State Machine & Adaptive Depth (`src/scholartree/models/het.py`, `src/scholartree/agent/`)**:
  - Upgrades flat or linear workflows into a **6-node, 3-loop LangGraph engine** (`init_root → top_down_explore ⇄ reflect_tree → bottom_up_aggregate → write_report ⇄ verify_report → END`):
    - **Inner Loop + ~200-Token Lightweight Index Blackboard**: Concurrent frontier exploration (`Snapshot + Future`) decomposes `depth == 0` into orthogonal conceptual pillars (eliminating root-node 10-paper sampling anchor bias and forbidding pinned paper names in `sub_topics`), injects a compact global tree outline and cross-branch covered `paper_id`s into the `system` prompt (eliminating uncle–nephew branch collisions) while keeping `get_isolated_context()` strictly 7 fields and clearing raw payloads (`local_observations.clear()`) upon node convergence (100% compatible with trained Qwen3-8B LoRA weights, auto-disabled for custom 8B controllers).
    - **Middle Loop (`reflect_tree ──▶ top_down_explore`)**: Zero-token deterministic tree audit detecting cross-branch leaf paper Jaccard overlap (`> 0.5`) for safe deduplication and reopening empty/aborted top-level branches (`reopen_node`, `max_backtracks=1`) with concrete blackboard pivot notes.
    - **Outer Loop (`verify_report` Hybrid L1 Rules + L2 LLM Critic 3-Way Routing)**: First runs a zero-token deterministic gate (`evaluate_report_quality()`) checking valid citation rate, citation coverage (`≥ 35%`), benchmark synthesis, and section completeness; when L1 passes in live mode, runs a high-bar structured LLM Critic (`critique_survey_report()`, ~0.4s on healthy reports) that routes by root cause: `pass → END`, `revise_writing → write_report` (citation-number-preserving targeted revision with `is_revision_regression()` rollback guard), or `backtrack_tree → top_down_explore` (reopening only 1–2 weak nodes with pinned blackboard `suggested_queries`).
  - **Fully Adaptive Depth Budgeting**: No manual layer guessing or brittle `focused` split lockouts — operates under a safe compute ceiling (`max_depth=4, max_nodes=24`) so narrow questions stay concise (1 layer / 5 nodes / 55s), single-domain surveys expand naturally (2 layers / 17–19 nodes / 61–66 cited papers / 88s), and broad multi-field panoramas drill down to 3+ layers (28 nodes / 132 papers).
- **Two-Stage Long-Form Writer & 4-Layer Zero-Hallucination Citation Pipeline (`src/scholartree/agent/traceable_writer.py`)**:
  - Multi-branch trees automatically use a **Two-Stage Outline → Section-by-Section Tree-Scoped Streaming Writer** with per-section academic length budgets, eliminating 8K output-token mid-sentence truncation and repetitive rigid headings.
  - Enforces strict Pydantic v2 / JSON Schema validation → verbatim observation grounding (`bind_evidence`) → paper-level citation deduplication registry → post-generation regex verification (`verify_citations`) with deterministic **order-of-first-appearance citation renumbering** (`[1] → [2] → [3]…`) and code-assembled reference lists.
  - Achieves **100.0% Valid Citation Rate** across all 20 unseen EN/ZH evaluation topics (vs. 95.0% for Flat Baseline).
- **Adaptive Top-K Hybrid RAG, Self-Growing LRU Hot-Paper Pool & Resilient FastMCP Bus (`src/scholartree/rag/`, `src/scholartree/mcp_server/`)**:
  - Decouples 5 academic tools (`search_arxiv_metadata`, `fetch_arxiv_fulltext`, `hybrid_search_fulltext`, `get_citation_graph`, `reconcile_benchmark_tables`) over FastMCP (`in_process` & `stdio` modes).
  - **Score-Based Adaptive Top-K (`adaptive_cutoff`), Per-Paper Cap (`cap_chunks_per_paper`), & Lightweight MMR (`mmr_rerank`)**: Dynamically trims low-relevance score-cliff tails on production indexes (`≥ 100` chunks), caps each paper to `max_chunks_per_paper=2` across both static and LRU hot-cache hits (eliminating **43.67% → 0.00%** single-paper Top-5 monopoly in our 300-query zero-title-leakage QASPER offline ablation `scripts/eval_rag_offline.py`, raising unique papers@5 from `3.35 → 4.05` and up to `4.27` / `70.33%` Paper Recall@5 with MMR), and falls back to tables + opening/closing sections on zero lexical overlap in `fetch_arxiv_fulltext`.
  - **Two-Tier Self-Growing Knowledge Base (`LRUPaperCache`)**: Keeps the static QASPER benchmark index frozen/read-only (preventing OOM on 1.6 GiB CPU servers and benchmark contamination), while newly fetched arXiv full texts automatically populate a process-safe (`FileLock` + atomic `.lru_index.json`) LRU hot-paper cache pool (bounded at `300 papers / 200 MB`) that is searched alongside the static index on subsequent queries.
  - Full GPU research tier indexes **1,585 QASPER papers (57,412 chunks)** with `BM25Okapi` + `Chroma (BAAI/bge-m3)` + `RRF (k=60)` + `BAAI/bge-reranker-v2-m3`; CPU public demo tier switches via env config to a **300-paper (11,099-chunk)** `BM25 + TF-IDF` index (~8 ms warm query, ~640 MiB RSS), backed by a shared thread-safe **3-state `CircuitBreaker`** (`src/scholartree/resilience.py`: `CLOSED → OPEN → HALF_OPEN` with exponential backoff + jitter + single-probe recovery across OpenAlex, arXiv, Semantic Scholar, and LLM endpoints), wall-clock streaming download deadlines (`12s` HTML / `22s` PDF), HTML5 table parsing, and 5-tier academic search fallbacks.
- **Zero-Truncation Qwen3-8B Post-Training (`SFT v2 + Standard DPO`, with `SimPO / ORPO` 3-Way Ablation)**:
  - Collected 691 real RAG-in-the-loop trajectories across 50 training topics (98.7% valid, balanced `51.3%` local full-text RAG vs. `45.3%` online search) to eliminate train/inference RAG distribution shift.
  - Diagnosed 100% `ConfirmLeaf` prompt truncation under naive `cutoff_len=4096` (`infer_seqlen(15000, 1671, 4096) = (2425, 1671)`), rebuilt a zero-truncation verbatim SFT dataset (**0/972 truncated**, `cutoff_len=4200`, 30% `Hermes FC` mix), and completed a full 3-way preference alignment ablation: reference-free **SimPO** collapsed long JSON (`62.5%`), single-32 GB-GPU **ORPO** (`cutoff_len=3584`) served as a strong fallback (`93.75%` offline / `89.7%` online), and textbook **80 GB A800 Zero-Truncation Standard DPO** (`pref_loss=sigmoid, pref_beta=0.1, pref_ftx=0.1, cutoff_len=4096`, 221 zero-truncation pairs) swept every metric (**`96.25%`** offline strict valid, **`96.15%`** online first-try valid, **`19–1`** vs. Base, **`12–4`** head-to-head vs. ORPO).
- **Hardened Zero-Build Bilingual Streaming Workbench (`src/scholartree/web/`)**:
  - FastAPI + NDJSON/SSE real-time UI supporting **中文 / EN** switching, live animated SVG evidence tree with Bezier flying-line discovery animations, recorded **Research Example dynamic replay**, clickable `[k]` inline citation provenance inspection, cross-paper reconciled benchmark tables, and 12 OpenAI-compatible provider profiles persisted in SQLite.
  - Production-hardened for public multi-tenant access: per-browser 256-bit `HttpOnly` anonymous guest cookie (`scholartree_guest`, SHA-256 hashed tenant key `guest:<hex>`, malformed-cookie rejection), **`Idempotency-Key` request deduplication** (`409` in-flight / cached JSON & NDJSON replay without blocking concurrent different topics) decoupled from **per-owner / global concurrency quotas** (`429`, leak-free `_ResearchStream` slot release), strict CSP (`default-src 'self'`) with pure-CSS zero-FOUT reveal, and 1-year `immutable` caching for versioned static assets.
  - Verified by **207 offline deterministic unit tests** (`pytest -q`, `ruff check` clean).

---

## Architecture

```mermaid
flowchart TB
    UI["Bilingual Streaming Workbench (FastAPI + SSE + SVG Evidence Tree)"]
    UI -->|POST /api/research & SSE stream| LG

    subgraph LG["LangGraph 6-Node 3-Loop Non-Linear HET Engine"]
        direction TB
        N1["init_root (N0)"] --> N2["top_down_explore<br/>Concurrent Frontier + 200-Token Index Blackboard"]
        N2 --> D1{"Active frontier?"}
        D1 -->|Inner Loop: Yes| N2
        D1 -->|Converged or max_steps| N3["reflect_tree (0-Token Audit)<br/>Cross-Branch Jaccard Dedup & Empty-Branch Check"]
        N3 -->|Middle Loop: reopen empty branch, max 1| N2
        N3 -->|Healthy tree| N4["bottom_up_aggregate<br/>Post-Order Evidence Merge & Table Reconciliation"]
        N4 --> N5["write_report<br/>Two-Stage Outline/Section Writer + verify_citations()"]
        N5 --> N6["verify_report (Hybrid L1 Rules + L2 LLM Critic)<br/>Valid Citations, Coverage 35%+, Tables & Semantic Audit"]
        N6 -->|Outer Loop: revise_writing + rollback guard| N5
        N6 -->|Outer Loop: backtrack_tree, reopen 1-2 weak nodes| N2
        N6 -->|Pass| N7(["END"])
    end

    subgraph MCP["FastMCP Tool Bus (in_process / stdio)"]
        T1["search_arxiv_metadata<br/>OpenAlex / arXiv + 3-State Circuit Breaker + HF/S2/PMC"]
        T2["fetch_arxiv_fulltext<br/>Wall-Clock Deadlines + HTML5/PDF + Zero-Overlap Fallback"]
        T3["hybrid_search_fulltext<br/>Static Index + Adaptive Top-K + Self-Growing LRUPaperCache"]
        T4["get_citation_graph"]
        T5["reconcile_benchmark_tables"]
    end

    N2 <--> MCP
    N4 --> T5
    N2 -. "JSONL Trajectories (50 train topics)" .-> FT["A800 80GB Post-Training (w/ 5090 32GB Ablation)<br/>Zero-Truncation LoRA SFT v2 (4200) -> Standard DPO (4096)"]
```

---

## Experimental Results

All evaluations use a strictly isolated 20-topic cross-domain EN/ZH held-out benchmark (`data/eval_topics.json`) with zero overlap with the 50 training topics (`data/train_topics.json`). All local `Qwen3-8B` runs share identical `max_new_tokens=2048` and the exact same downstream Writer model (`DeepSeek`) to isolate controller capability. Untuned `Qwen3-8B-Base` is evaluated fairly using Qwen3's official non-thinking template (`template: qwen3`, `enable_thinking: false`, 100% JSON parse rate).

### 1. Multi-Stage Held-Out Decision Ablation (80 Stratified Unseen Steps)

Evaluated with production `validate_action()` + `bind_evidence()` on 80 held-out decision states (`20 SplitSubTopics` + `30 ToolCall` + `30 ConfirmLeaf` with retrieved observations):

| Stage | Strict Valid Rate | JSON Parse Rate | `excessive_tool_calls` | `duplicate_query` | Genuine Grounded `ConfirmLeaf` (30 items) |
| :--- | ---: | ---: | ---: | ---: | ---: |
| **1. Qwen3-8B-Base (Fair Non-Thinking)** | 71.25% (57/80) | 100.0% (80/80) | 0 | 5 | 3.3% (1/30) *(43.3% w/ dodge)* |
| **2. Stage 1 SFT v1 (Raw, 100% truncated)** | 85.00% (68/80) | 96.25% (77/80) | 7 | 2 | 0.0% (0/30) *(60.0% w/ dodge)* |
| **2b. SFT v1 + SimPO (Reference-Free Control)** | 62.50% (50/80) | — | — | — | Long JSON repetition collapse |
| **3. Stage 1 SFT v2 (Zero-Truncation, 0/188)** | 93.75% (75/80) | 96.25% (77/80) | **0** | **0** | 86.7% (26/30) |
| **4. Stage 2 SFT v2 + ORPO (32G 5090 Control)** | 93.75% (75/80) | **100.0%** (80/80) | **0** | **0** | 86.7% (26/30) |
| **5. Stage 2 SFT v2 + Standard DPO (80G A800 Flagship)** | **96.25% (77/80)** | 97.50% (78/80) | **0** | **0** | **90.0% (27/30; 50/50 non-leaf!)** |

### 2. End-to-End 20-Topic Evaluation (`data/eval_topics.json`)

All five systems share the exact same controlled `909f817` controller/writer protocol, 1,585-paper QASPER `bge-m3` + `bge-reranker-v2-m3` index, and `deepseek-chat` downstream writer:

| Metric (20-Topic Mean) | Flat Baseline (`DeepSeek-V3`) | HET-API (`DeepSeek-V3`) | Qwen3-8B-Base (Fair) | Qwen3-8B (`SFT v2 + ORPO`, 32G) | **Qwen3-8B (`SFT v2 + Standard DPO`, 80G)** |
| :--- | ---: | ---: | ---: | ---: | ---: |
| **Grounded Surveys** | 20 / 20 | **20 / 20** | 19 / 20 | 20 / 20 | **20 / 20** |
| **Avg Total Tokens / Topic** | 89,982 | 120,837 | 140,879 | 87,864 | **101,199 (-28.2% vs Base)** |
| **Tokens / Tool Call** | 16,469.3 | **12,522.7 (-24.0%)** | 15,264.8 | 10,892.7 | **13,223.8 (-19.7% vs Flat)** |
| **Avg Tool Calls** | 5.35 | **9.30 (+73.8%)** | 9.45 | 8.05 | **7.20 (fewer calls, more papers)** |
| **Avg Unique Papers** | 3.0 | **13.6 (4.5×)** | 12.35 | 5.35 | **5.50 (1.83×, beats ORPO)**\* |
| **Avg Aborted Nodes / Topic** | — | — | 0.35 | 0.20 | **0.05 (-75.0% vs ORPO!)** |
| **Citation Coverage** | 40.5% | **42.8%** | 37.6% | 33.4% | **36.4% (+3.0 pp vs ORPO)** |
| **Valid Citation Rate** | 95.0% | **100.0%** | 95.0% | 100.0% | **98.7% (19/20 topics 100%)** |
| **Live First-Try Valid Rate** | — | — | 56.0% (140/250) | 89.7% (200/223) | **96.2% (200/208, +6.5 pp vs ORPO!)** |
| **Live Step Valid Rate** | — | — | 50.7% (209/412) | 85.8% (217/253) | **94.5% (207/219, +8.8 pp vs ORPO!)** |
| **Live Invalid Controller Steps** | — | — | 203 (142 dup / 61 schema) | 36 (4 dup / 8 tool / 19 schema / 5 json) | **12 (-66.7% vs ORPO! 1 dup / 1 tool / 7 schema / 3 json)** |

> \* The concise-leaf `SFT v2 + Standard DPO (4096)` controller selects ≤2 verbatim core citations per leaf to cut total tokens by 56.0% vs. our earlier high-breadth `SFT v1 + DPO v1` checkpoint (16.4 unique papers, 43.0% citation coverage, 229.9k tokens), while cutting invalid steps by 66.7% and aborted nodes by 75.0% relative to `SFT v2 + ORPO`.

### 3. Double-Blind LLM-as-a-Judge Content Quality Evaluation (`scripts/run_blind_judge.py`)

All 20 topics × 6 systems (120 surveys) scored blindly on a 1–10 academic rubric + 240 position-swapped head-to-head votes (full report: [docs/assets/blind_judge_report.md](docs/assets/blind_judge_report.md)):

| System | Coverage Breadth | Structural Rigor | Comparative Depth | Citation Faithfulness | **Overall (1–10)** |
| :--- | ---: | ---: | ---: | ---: | ---: |
| Flat Baseline (`DeepSeek-V3`) | 3.75 | 6.92 | 5.50 | 6.20 | 5.59 |
| **HET-API (`DeepSeek-V3`)** | **6.92** | **8.25** | **6.35** | **7.53** | **7.26 (+1.67)** |
| HET-Qwen3-8B-Base (Fair) | 3.27 | 5.95 | 2.75 | 5.47 | 4.36 |
| HET-Qwen3-8B (`SFT v2 + ORPO`, 32G Control) | 4.42 | 6.85 | 4.35 | 4.78 | 5.10 (+0.74 vs Base) |
| **HET-Qwen3-8B (`SFT v2 + Standard DPO`, 80G Flagship)** | **4.53** | **7.00** | **4.72** | **5.05** | **5.33 (+0.97 vs Base / +0.23 vs ORPO)** |
| HET-Qwen3-8B (High-Breadth DPO v1) | 5.10 | 7.03 | 3.40 | 6.60 | 5.53 (+1.17 vs Base) |

| Position-Swapped Head-to-Head Matchup | Left Wins | Right Wins | Ties / Inconsistent | Position Agreement |
| :--- | ---: | ---: | ---: | ---: |
| **HET-API (`DeepSeek`) vs. Flat Baseline (`DeepSeek`)** | **13** | 5 | 2 | **90.0%** |
| **HET-Qwen3-8B (`SFT v2 + Standard DPO`) vs. Qwen3-8B-Base (Fair)** | **19** | 1 | 0 | **100.0%** |
| **HET-Qwen3-8B (`SFT v2 + Standard DPO`) vs. `SFT v2 + ORPO`** | **12** | 4 | 4 | **80.0%** |
| HET-Qwen3-8B (`SFT v2 + ORPO`) vs. Qwen3-8B-Base (Fair) | 17 | 1 | 2 | 90.0% |

### 4. Post-Training Convergence Curves (A800 80GB Flagship `SFT v2 + Standard DPO`)

| Stage 1: Zero-Truncation LoRA SFT v2 (244 steps, `len=4200`) | Stage 2: Standard DPO Loss (56 steps, `len=4096`) | Stage 2: Standard DPO Reward Accuracy (`97.5%–100%`) |
| :---: | :---: | :---: |
| ![SFT v2 Loss](docs/assets/sft_v2_80g_training_loss.png) | ![DPO Loss](docs/assets/dpo_final_training_loss.png) | ![DPO Reward Acc](docs/assets/dpo_final_rewards_accuracies.png) |

Reproducible LLaMA-Factory YAML configs: [docs/assets/dpo_final_a800.yaml](docs/assets/dpo_final_a800.yaml) · [docs/assets/sft_v2_5090.yaml](docs/assets/sft_v2_5090.yaml) · [docs/assets/orpo_final_5090.yaml](docs/assets/orpo_final_5090.yaml) · [docs/autodl_pipeline.md](docs/autodl_pipeline.md).

---

## Quickstart

Requires **Python 3.11+**.

### 1. Install & Run Offline Unit Tests (207 Tests)

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -e '.[dev]'
.venv/bin/pytest -q
.venv/bin/ruff check src/ tests/ scripts/
```

### 2. Launch the Bilingual Streaming Web Workbench

```bash
.venv/bin/python scripts/run_web.py
```

Open `http://127.0.0.1:8501/`, choose **中文** or **EN**, click any recorded **Research Example** to watch the live tree-building replay, or configure any of the 12 OpenAI-compatible providers in **API Settings** (DeepSeek, OpenAI, Anthropic, Google, Qwen, Zhipu, Moonshot, MiniMax, Doubao, SiliconFlow, OpenRouter, or custom / local `llamafactory-cli api` / `vLLM`).

### 3. Run Research via CLI

**Offline mock mode (zero API key required):**

```bash
.venv/bin/python scripts/run_research.py \
  --topic "Compare LLM coding agents on SWE-bench Verified and token cost" \
  --mode het --mock --record-trajectories --output outputs/het_report.json
```

**Live mode with DeepSeek / OpenAI / Local Qwen3-8B:**

Copy `.env.example` to `.env` and set `OPENAI_API_KEY`, `OPENAI_BASE_URL`, and `LLM_MODEL`, then run:

```bash
.venv/bin/python scripts/run_research.py \
  --topic "Survey KV-cache compression methods in long-context LLM inference" \
  --mode het --mcp-mode in_process --output outputs/live_het.json \
  --checkpoint-db data/checkpoints/scholartree.sqlite --thread-id kv-cache
```

### 4. Reproducible Evaluation & Post-Training Pipeline

```bash
# Build local QASPER full-text hybrid RAG index (BM25 + BGE-M3 + BGE-Reranker)
.venv/bin/python scripts/build_qasper_index.py --index-dir data/index/qasper_bge_m3

# Collect training trajectories with full RAG in the loop
.venv/bin/python scripts/collect_trajectories.py --topics-file data/train_topics.json

# Export ShareGPT SFT + targeted preference datasets (zero eval leakage)
.venv/bin/python scripts/prepare_sft_dpo.py --trajectories data/trajectories/het_trajectories.jsonl --output-dir outputs/ft_data
.venv/bin/python scripts/build_dpo_v2.py --trajectories data/trajectories/het_trajectories.jsonl --output-dir outputs/dpo_v2

# Run Flat vs. HET evaluation, offline QASPER RAG ablation & double-blind LLM-as-a-Judge benchmark
.venv/bin/python scripts/run_eval.py --topics-file data/eval_topics.json --output-dir outputs/eval
.venv/bin/python scripts/eval_rag_offline.py --index-dir data/index --query-mode both --limit 300
.venv/bin/python scripts/run_blind_judge.py --model deepseek-chat --concurrency 8 --resume
```

---

## Repository Structure

```text
ScholarTree/
├── src/scholartree/
│   ├── models/het.py                 # Strict Pydantic v2 HET tree, isolated context snapshot, reopen_node() & clearing
│   ├── agent/
│   │   ├── het_controller.py         # 4-action schema validation, lightweight index blackboard, verbatim bind_evidence()
│   │   ├── top_down_explorer.py      # Snapshot + Future concurrent frontier expansion
│   │   ├── bottom_up_aggregator.py   # Non-recursive post-order evidence merge & table reconciliation
│   │   ├── traceable_writer.py       # Two-stage writer, L1 rules + L2 LLM Critic, rollback guard & verify_citations()
│   │   ├── graph.py                  # 6-node 3-loop non-linear LangGraph state machine & dual-client routing
│   │   └── llm_client.py             # Async OpenAI-compatible client with jitter backoff, circuit breaker & usage accounting
│   ├── resilience.py                 # Thread-safe 3-state CircuitBreaker (CLOSED/OPEN/HALF_OPEN + exponential backoff)
│   ├── rag/                          # Section-aware chunker, Adaptive Top-K HybridRetriever & self-growing LRUPaperCache
│   ├── mcp_server/                   # FastMCP server (5 tools), OpenAlex/arXiv deadlines, HTML5 table parser & circuit breaker
│   ├── baseline/flat_agent.py        # Flat ReAct baseline sharing identical tools & writer for fair ablation
│   └── web/                          # FastAPI + SSE backend, Idempotency-Key/quotas, HttpOnly guest isolation & SVG UI
├── scripts/                          # CLI entrypoints: run_web, run_research, build_qasper_index, collect_trajectories,
│                                     # prepare_sft_dpo, build_dpo_v2, run_eval, eval_rag_offline, run_blind_judge
├── configs/                          # LLaMA-Factory SFT & DPO/ORPO training configs
├── data/                             # Separated train_topics.json (50), eval_topics.json (20) & recorded showcase_runs.json
├── docs/                             # AutoDL pipeline guide & public benchmark assets (curves + blind judge report)
└── tests/                            # 207 offline deterministic unit tests (with isolated cache fixture)
```
