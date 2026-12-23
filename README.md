# ScholarTree

**Hierarchical Evidence-Tree (HET) Deep-Research Agent with Hybrid RAG, FastMCP, and Qwen3-8B Two-Stage Post-Training (Zero-Truncation SFT + ORPO)**

🔗 **Live Bilingual Web Demo**: [https://scholartree.fanlab.top](https://scholartree.fanlab.top) *(Click any **Research Example** to watch the real recorded tree-building & flying-line replay and inspect interactive `[k]` citation-to-node provenance arcs immediately with zero setup, or supply your own API key across 12 supported providers in API Settings for live research!)*

> **中文简介**：ScholarTree 是一个面向学术深度调研与长篇综述生成的多智能体系统。针对传统线性 ReAct Agent 在长链路检索中的 $O(N^2)$ 上下文膨胀、分支撞车与引用幻觉痛点，本项目基于 **LangGraph + FastMCP** 原生构建了 **6 节点三环非线性层级证据树（HET）引擎**（内环并发探索 + 极简索引黑板、中环零 Token 确定性树体检与受限回溯、外环质量门禁与定点修订），配套 **自适应 Top-K 混合检索 + 自增长 LRU 论文热池**（1,585 篇 QASPER 全文静态基准库 + 进程安全热池自动扩容检索）、**中英双语实时流式 SVG 工作台**，并完成了单卡 RTX 5090 上的 **Qwen3-8B BF16 LoRA 零截断 SFT + ORPO 两阶段微调**与严格隔离四路消融评测。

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
    - **Inner Loop + ~200-Token Lightweight Index Blackboard**: Concurrent frontier exploration (`Snapshot + Future`) injects a compact global tree outline and cross-branch covered `paper_id`s into the `system` prompt (eliminating uncle–nephew branch collisions) while keeping `get_isolated_context()` strictly 7 fields and clearing raw payloads (`local_observations.clear()`) upon node convergence (100% compatible with trained Qwen3-8B LoRA weights, auto-disabled for custom 8B controllers).
    - **Middle Loop (`reflect_tree ──▶ top_down_explore`)**: Zero-token deterministic tree audit detecting cross-branch leaf paper Jaccard overlap (`> 0.5`) for safe deduplication and reopening empty/aborted top-level branches (`reopen_node`, `max_backtracks=1`) with concrete blackboard pivot notes.
    - **Outer Loop (`verify_report ──▶ write_report`)**: Zero-token deterministic quality gate (`evaluate_report_quality()`) verifying valid citation rate, citation coverage (`≥ 35%`), benchmark synthesis, and section completeness; healthy drafts pass directly to `END` at 0 extra cost, while failing drafts trigger at most 1 citation-number-preserving targeted revision (`max_revisions=1`).
  - **Fully Adaptive Depth Budgeting**: No manual layer guessing in the UI — uses `branch_scope` (`core` vs. `focused`) under a safe compute ceiling (`max_depth=4, max_nodes=24`) so narrow questions stay concise (e.g., 1 layer / 5 nodes / 55s), single-domain surveys expand naturally (2 layers / 17 nodes / 66 papers / 88s), and broad multi-field panoramas drill down to 3+ layers (28 nodes / 132 papers).
- **Two-Stage Long-Form Writer & 4-Layer Zero-Hallucination Citation Pipeline (`src/scholartree/agent/traceable_writer.py`)**:
  - Multi-branch trees automatically use a **Two-Stage Outline → Section-by-Section Tree-Scoped Streaming Writer** with per-section academic length budgets, eliminating 8K output-token mid-sentence truncation and repetitive rigid headings.
  - Enforces strict Pydantic v2 / JSON Schema validation → verbatim observation grounding (`bind_evidence`) → paper-level citation deduplication registry → post-generation regex verification (`verify_citations`) with deterministic **order-of-first-appearance citation renumbering** (`[1] → [2] → [3]…`) and code-assembled reference lists.
  - Achieves **100.0% Valid Citation Rate** across all 20 unseen EN/ZH evaluation topics (vs. 95.0% for Flat Baseline).
- **Adaptive Top-K Hybrid RAG, Self-Growing LRU Hot-Paper Pool & Resilient FastMCP Bus (`src/scholartree/rag/`, `src/scholartree/mcp_server/`)**:
  - Decouples 5 academic tools (`search_arxiv_metadata`, `fetch_arxiv_fulltext`, `hybrid_search_fulltext`, `get_citation_graph`, `reconcile_benchmark_tables`) over FastMCP (`in_process` & `stdio` modes).
  - **Score-Based Adaptive Top-K (`adaptive_cutoff`)**: Dynamically trims low-relevance score-cliff tails on production indexes (`≥ 100` chunks) instead of returning fixed noisy chunks, paired with a zero-overlap fallback in `fetch_arxiv_fulltext` that prioritizes tables + opening/closing sections.
  - **Two-Tier Self-Growing Knowledge Base (`LRUPaperCache`)**: Keeps the static QASPER benchmark index frozen/read-only (preventing OOM on 1.6 GiB CPU servers and benchmark contamination), while newly fetched arXiv full texts automatically populate a process-safe (`FileLock` + atomic `.lru_index.json`) LRU hot-paper cache pool (bounded at `300 papers / 200 MB`) that is searched alongside the static index on subsequent queries.
  - Full GPU research tier indexes **1,585 QASPER papers (57,412 chunks)** with `BM25Okapi` + `Chroma (BAAI/bge-m3)` + `RRF (k=60)` + `BAAI/bge-reranker-v2-m3`; CPU public demo tier switches via env config to a **300-paper (11,099-chunk)** `BM25 + TF-IDF` index (~8 ms warm query, ~640 MiB RSS), backed by OpenAlex primary discovery, wall-clock streaming download deadlines (`12s` HTML / `22s` PDF), HTML5 table parsing, and HuggingFace / Semantic Scholar / Europe PMC fallbacks.
- **Zero-Truncation Qwen3-8B Post-Training (`SFT v2 + ORPO`)**:
  - Collected 691 real RAG-in-the-loop trajectories across 50 training topics (98.7% valid, balanced `51.3%` local full-text RAG vs. `45.3%` online search) to eliminate train/inference RAG distribution shift.
  - Diagnosed 100% `ConfirmLeaf` prompt truncation under naive `cutoff_len=4096` (`infer_seqlen(15000, 1671, 4096) = (2425, 1671)`), rebuilt a zero-truncation verbatim SFT dataset (0/188 truncated, 972 examples with 30% `Hermes FC` mix), and aligned with reference-free length-normalized **ORPO** (EMNLP 2024, `cutoff_len=3584`, 208 targeted zero-leakage preference pairs) on a single 32 GB RTX 5090.
- **Hardened Zero-Build Bilingual Streaming Workbench (`src/scholartree/web/`)**:
  - FastAPI + NDJSON/SSE real-time UI supporting **中文 / EN** switching, live animated SVG evidence tree with Bezier flying-line discovery animations, recorded **Research Example dynamic replay**, clickable `[k]` inline citation provenance inspection, cross-paper reconciled benchmark tables, and 12 OpenAI-compatible provider profiles persisted in SQLite.
  - Production-hardened for public multi-tenant access: per-browser 256-bit `HttpOnly` anonymous guest cookie (`scholartree_guest`, SHA-256 hashed tenant key `guest:<hex>`, malformed-cookie rejection) isolating unauthenticated history and API keys, strict CSP (`default-src 'self'`) with pure-CSS zero-FOUT reveal, and 1-year `immutable` caching for versioned static assets.
  - Verified by **177 offline deterministic unit tests** (`pytest -q`, `ruff check` clean).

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
        N5 --> N6["verify_report (0-Token Quality Gate)<br/>Valid Citations, Coverage 35%+, Tables & Structure"]
        N6 -->|Outer Loop: targeted revision, max 1| N5
        N6 -->|Pass| N7(["END"])
    end

    subgraph MCP["FastMCP Tool Bus (in_process / stdio)"]
        T1["search_arxiv_metadata<br/>OpenAlex / arXiv + Circuit Breaker + HF/S2/PMC"]
        T2["fetch_arxiv_fulltext<br/>Wall-Clock Deadlines + HTML5/PDF + Zero-Overlap Fallback"]
        T3["hybrid_search_fulltext<br/>Static Index + Adaptive Top-K + Self-Growing LRUPaperCache"]
        T4["get_citation_graph"]
        T5["reconcile_benchmark_tables"]
    end

    N2 <--> MCP
    N4 --> T5
    N2 -. "JSONL Trajectories (50 train topics)" .-> FT["Single-GPU RTX 5090 Post-Training<br/>Zero-Truncation LoRA SFT v2 (243 steps) -> ORPO (39 steps)"]
```

---

## Experimental Results

All evaluations use a strictly isolated 20-topic cross-domain EN/ZH held-out benchmark (`data/eval_topics.json`) with zero overlap with the 50 training topics (`data/train_topics.json`). All local `Qwen3-8B` runs share identical `max_new_tokens=2048` and the exact same downstream Writer model (`DeepSeek`) to isolate controller capability. Untuned `Qwen3-8B-Base` is evaluated fairly using Qwen3's official non-thinking template (`template: qwen3`, `enable_thinking: false`, 100% JSON parse rate).

### 1. Four-Stage Held-Out Decision Ablation (80 Stratified Unseen Steps)

Evaluated with production `validate_action()` + `bind_evidence()` on 80 held-out decision states (`20 SplitSubTopics` + `30 ToolCall` + `30 ConfirmLeaf` with retrieved observations):

| Stage | Strict Valid Rate | JSON Parse Rate | `excessive_tool_calls` | `duplicate_query` | Genuine Grounded `ConfirmLeaf` (30 items) |
| :--- | ---: | ---: | ---: | ---: | ---: |
| **1. Qwen3-8B-Base (Fair Non-Thinking)** | 71.25% (57/80) | 100.0% (80/80) | 0 | 5 | 3.3% (1/30) *(43.3% w/ dodge)* |
| **2. Stage 1 SFT v1 (Raw, 100% truncated)** | 85.00% (68/80) | 96.25% (77/80) | 7 | 2 | 0.0% (0/30) *(60.0% w/ dodge)* |
| **3. Stage 1 SFT v2 (Zero-Truncation, 0/188)** | **93.75%** (75/80) | 96.25% (77/80) | **0** | **0** | **86.7% (26/30)** |
| **4. Stage 2 SFT v2 + ORPO (Final)** | **93.75%** (75/80) | **100.0% (80/80)** | **0** | **0** | **86.7% (26/30)** |

### 2. End-to-End 20-Topic Evaluation (`data/eval_topics.json`)

| Metric (20-Topic Mean) | Flat Baseline (`DeepSeek-V3`) | HET-API (`DeepSeek-V3`) | Qwen3-8B-Base (Fair Non-Thinking) | **Qwen3-8B (`SFT v2 + ORPO`)** |
| :--- | ---: | ---: | ---: | ---: |
| **Grounded Surveys** | 20 / 20 | **20 / 20** | 19 / 20 | **20 / 20** |
| **Avg Total Tokens / Topic** | 89,982 | 120,837 | 140,879 | **87,864 (-37.6% vs Base)** |
| **Tokens / Tool Call** | 16,469.3 | **12,522.7 (-24.0% vs Flat)** | 15,264.8 | **10,892.7 (-33.9% vs Flat)** |
| **Avg Tool Calls** | 5.35 | **9.30 (+73.8%)** | 9.45 | **8.05 (+50.5%)** |
| **Avg Unique Papers** | 3.0 | **13.6 (4.5×)** | 12.35 | **5.35 (1.8×, concise-leaf)**\* |
| **Valid Citation Rate** | 95.0% | **100.0%** | 95.0% | **100.0% (zero hallucination)** |
| **Live First-Try Valid Rate** | — | — | 56.0% (140/250) | **89.7% (200/223, +33.7 pp)** |
| **Live Step Valid Rate** | — | — | 50.7% (209/412) | **85.8% (217/253, +35.1 pp)** |
| **Live `duplicate_query` / `schema` Errors** | — | — | 142 / 61 | **4 (-97.2%) / 19 (-68.9%)** |

> \* The concise-leaf `SFT v2 + ORPO` controller selects ≤2 verbatim core citations per leaf to cut total tokens by 61.8% vs. our earlier high-breadth `SFT v1 + DPO v1` checkpoint (16.4 unique papers, 43.0% citation coverage, 229.9k tokens).

### 3. Double-Blind LLM-as-a-Judge Content Quality Evaluation (`scripts/run_blind_judge.py`)

All 20 topics × 5 systems (100 surveys) scored blindly on a 1–10 academic rubric + 160 position-swapped head-to-head votes (full report: [docs/assets/blind_judge_report.md](docs/assets/blind_judge_report.md)):

| System | Coverage Breadth | Structural Rigor | Comparative Depth | Citation Faithfulness | **Overall (1–10)** |
| :--- | ---: | ---: | ---: | ---: | ---: |
| Flat Baseline (`DeepSeek-V3`) | 3.75 | 6.92 | 5.50 | 6.20 | 5.59 |
| **HET-API (`DeepSeek-V3`)** | **6.92** | **8.25** | **6.35** | **7.53** | **7.26 (+1.67)** |
| HET-Qwen3-8B-Base (Fair) | 3.27 | 5.95 | 2.75 | 5.47 | 4.36 |
| **HET-Qwen3-8B (`SFT v2 + ORPO`)** | **4.42** | **6.85** | **4.35** | 4.78 | **5.10 (+0.74 vs Base)** |
| HET-Qwen3-8B (High-Breadth DPO v1) | 5.10 | 7.03 | 3.40 | 6.60 | 5.53 (+1.17 vs Base) |

| Position-Swapped Head-to-Head Matchup | Left Wins | Right Wins | Ties / Inconsistent | Position Agreement |
| :--- | ---: | ---: | ---: | ---: |
| **HET-API (`DeepSeek`) vs. Flat Baseline (`DeepSeek`)** | **13** | 5 | 2 | **90.0%** |
| **HET-Qwen3-8B (`SFT v2 + ORPO`) vs. Qwen3-8B-Base (Fair)** | **17** | 1 | 2 | **90.0%** |

### 4. RTX 5090 Training Convergence Curves

| Stage 1: Zero-Truncation LoRA SFT v2 (243 steps) | Stage 2: ORPO Loss (39 steps, `cutoff_len=3584`) | Stage 2: ORPO Reward Accuracy |
| :---: | :---: | :---: |
| ![SFT v2 Loss](docs/assets/sft_v2_training_loss.png) | ![ORPO Loss](docs/assets/orpo_training_loss.png) | ![ORPO Reward Acc](docs/assets/orpo_rewards_accuracies.png) |

Reproducible LLaMA-Factory YAML configs: [docs/assets/sft_v2_5090.yaml](docs/assets/sft_v2_5090.yaml) · [docs/assets/orpo_final_5090.yaml](docs/assets/orpo_final_5090.yaml) · [docs/autodl_pipeline.md](docs/autodl_pipeline.md).

---

## Quickstart

Requires **Python 3.11+**.

### 1. Install & Run Offline Unit Tests (177 Tests)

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

# Run Flat vs. HET evaluation & double-blind LLM-as-a-Judge quality benchmark
.venv/bin/python scripts/run_eval.py --topics-file data/eval_topics.json --output-dir outputs/eval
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
│   │   ├── traceable_writer.py       # Two-stage writer, evaluate_report_quality(), targeted revision & verify_citations()
│   │   ├── graph.py                  # 6-node 3-loop non-linear LangGraph state machine & dual-client routing
│   │   └── llm_client.py             # Async OpenAI-compatible client with auto parameter fallback & usage accounting
│   ├── rag/                          # Section-aware chunker, Adaptive Top-K HybridRetriever & self-growing LRUPaperCache
│   ├── mcp_server/                   # FastMCP server (5 tools), OpenAlex/arXiv deadlines, HTML5 table parser & circuit breaker
│   ├── baseline/flat_agent.py        # Flat ReAct baseline sharing identical tools & writer for fair ablation
│   └── web/                          # FastAPI + SSE backend, adaptive depth defaults, HttpOnly guest isolation & SVG UI
├── scripts/                          # CLI entrypoints: run_web, run_research, build_qasper_index, collect_trajectories,
│                                     # prepare_sft_dpo, build_dpo_v2, run_eval, run_blind_judge
├── configs/                          # LLaMA-Factory SFT & DPO/ORPO training configs
├── data/                             # Separated train_topics.json (50), eval_topics.json (20) & recorded showcase_runs.json
├── docs/                             # AutoDL pipeline guide & public benchmark assets (curves + blind judge report)
└── tests/                            # 177 offline deterministic unit tests (with isolated cache fixture)
```
