# AutoDL 上的 ScholarTree 全流程

适用环境为单张 RTX 4090 24 GB 或 A100 40/80 GB、Linux、Python 3.11 或 3.12，以及支持所选 PyTorch 和 vLLM CUDA 包的 NVIDIA 驱动。下面假定项目已上传到 `/root/autodl-tmp/ScholarTree`，模型缓存、索引和训练产物放在数据盘。命令使用 Bash。

## 0. 安装环境并配置 Teacher

```bash
cd /root/autodl-tmp/ScholarTree
export ST_ROOT="$PWD"
export HF_ENDPOINT=https://hf-mirror.com
export HF_HOME=/root/autodl-tmp/huggingface
export PIP_CACHE_DIR=/root/autodl-tmp/pip-cache
mkdir -p "$HF_HOME" "$PIP_CACHE_DIR"
nvidia-smi

python3 -m venv --system-site-packages .venv
source .venv/bin/activate
pip install -e ".[ml,dev]"
python -c 'import torch; assert torch.cuda.is_available(); print(torch.cuda.get_device_name(0), torch.version.cuda)'
```

优先使用 AutoDL 镜像自带的 CUDA PyTorch。`torch.cuda.is_available()` 应返回 `True`。已经配置过 `.env` 时，保留已有密钥并按下列字段调整。

```bash
if [ ! -e .env ]; then
  read -rsp 'DeepSeek API key: ' ST_TEACHER_KEY
  printf '\n'
  (umask 077; cat > .env <<EOF
OPENAI_API_KEY=$ST_TEACHER_KEY
OPENAI_BASE_URL=https://api.deepseek.com
LLM_MODEL=deepseek-flash
EMBEDDING_BACKEND=bge-m3
RERANKER_BACKEND=bge-reranker
INDEX_DIR=data/index/qasper_bge_m3
EOF
  )
  unset ST_TEACHER_KEY
fi
```

如使用 Moonshot，把密钥替换为 Moonshot 的密钥，并将 `OPENAI_BASE_URL`、`LLM_MODEL` 分别设为 `https://api.moonshot.cn/v1` 和 `kimi-k2.5`。在同一次实验中保持 Teacher 配置一致。[DeepSeek API](https://api-docs.deepseek.com/) · [Moonshot Kimi-K2.5](https://github.com/MoonshotAI/Kimi-K2.5)

## 1. 建立 1,585 篇 QASPER 的 BM25 + BGE-M3 + Chroma 索引

```bash
cd "$ST_ROOT"
.venv/bin/python scripts/build_qasper_index.py \
  --source qasper \
  --embedding-backend bge-m3 \
  --index-dir data/index/qasper_bge_m3
```

命令会读取官方 train、dev、test 归档。完成时查看输出中的 `from 1585 qasper papers`。`HF_ENDPOINT` 用于 BGE 模型下载，QASPER 原始归档由 Ai2 的 S3 地址提供。索引写入完成后再启动采集。[QASPER 数据集](https://huggingface.co/datasets/allenai/qasper)

## 2. 采集 50 个题目的 Teacher 轨迹

```bash
cd "$ST_ROOT"
.venv/bin/python scripts/collect_trajectories.py \
  --topics-file data/train_topics.json \
  --trajectories data/trajectories/autodl/het_trajectories.jsonl \
  --state-file data/trajectories/autodl/collect_state.json \
  --max-depth 2 --concurrency 3 --mcp-mode in_process --disable-thinking
```

训练集包含 30 个 NLP、15 个智能体及 AI 系统、5 个医疗 AI 题目，其中英文 35 个、中文 15 个。Teacher 通过 MCP 调用 arXiv 元数据搜索、arXiv 全文抓取及本地混合检索。本地检索使用 BGE-M3 和 BM25 召回，再用 BGE Reranker 重排。可先追加 `--limit 2` 验证真实 API，然后去掉该参数采集剩余题目。遇到限流时可降到 `--concurrency 1`。

中断或部分失败后重跑同一命令。已提交的题目 ID 会跳过，未提交的题目从头重跑。轨迹和状态文件需成对保留。进度统计按本次调用计算，`total_tokens` 包含成功题目的完整图运行用量，`valid_records` 和 `invalid_records` 统计其中的控制器尝试。继续训练前确认状态文件中的 50 个 ID 已收齐。

## 3. 导出 SFT / DPO 数据并训练 Qwen3-8B

先在 Hugging Face 登录，打开数据集页面接受 xLAM 访问条款，再使用有读取权限的 Token 登录命令行。在服务器无法访问 Hugging Face 时，可在另一台机器下载相同 JSON 文件并上传到下列目录。[xLAM 数据集及访问条款](https://huggingface.co/datasets/Salesforce/xlam-function-calling-60k)

```bash
cd "$ST_ROOT"
export ST_FT="$ST_ROOT/outputs/autodl/ft_data"
export ST_LLAMA=/root/autodl-tmp/LLaMA-Factory
export ST_TRAIN_ENV=/root/autodl-tmp/llama-factory-env
mkdir -p outputs/autodl/xlam

HF_ENDPOINT=https://huggingface.co .venv/bin/hf auth login
HF_ENDPOINT=https://huggingface.co .venv/bin/hf download \
  Salesforce/xlam-function-calling-60k xlam_function_calling_60k.json \
  --repo-type dataset --local-dir outputs/autodl/xlam

.venv/bin/python scripts/prepare_sft_dpo.py \
  --trajectories data/trajectories/autodl/het_trajectories.jsonl \
  --xlam-file outputs/autodl/xlam/xlam_function_calling_60k.json \
  --xlam-limit 2500 --fallback-dpo-pairs 100 \
  --output-dir "$ST_FT"
```

SFT 混合 2,500 条 xLAM 样本与有效 HET 动作。DPO 使用同一控制器决策中先被拒绝、后被接受的轨迹。若这样的决策为零，`--fallback-dpo-pairs 100` 会从有效 HET 动作生成最多 100 对样本，拒绝项缺少动作的必填字段。导出日志会标明合成数量。将合成数量与训练结果一起记录。

```bash
git clone --depth 1 --branch v0.9.4 https://github.com/hiyouga/LlamaFactory.git "$ST_LLAMA"
.venv/bin/python -m pip install uv
.venv/bin/uv venv --python "$(command -v python3)" "$ST_TRAIN_ENV"
.venv/bin/uv pip install --python "$ST_TRAIN_ENV/bin/python" --torch-backend=auto \
  -e "$ST_LLAMA" bitsandbytes

cp "$ST_FT/sft_train.json" "$ST_FT/dpo_train.json" "$ST_LLAMA/data/"
.venv/bin/python - "$ST_FT/dataset_info.json" "$ST_LLAMA/data/dataset_info.json" <<'PY'
import json
import sys
from pathlib import Path

generated, registered = map(Path, sys.argv[1:])
datasets = json.loads(registered.read_text(encoding="utf-8"))
datasets.update(json.loads(generated.read_text(encoding="utf-8")))
registered.write_text(json.dumps(datasets, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
PY
```

下面是追加到 `LLaMA-Factory/data/dataset_info.json` 的两个条目。上面的命令会自动完成注册。

```json
{
  "scholartree_sft": {
    "file_name": "sft_train.json",
    "formatting": "sharegpt",
    "columns": {"messages": "conversations"},
    "tags": {"role_tag": "from", "content_tag": "value", "user_tag": "human", "assistant_tag": "gpt", "system_tag": "system"}
  },
  "scholartree_dpo": {
    "file_name": "dpo_train.json",
    "formatting": "sharegpt",
    "ranking": true,
    "columns": {"messages": "conversations", "chosen": "chosen", "rejected": "rejected"},
    "tags": {"role_tag": "from", "content_tag": "value", "user_tag": "human", "assistant_tag": "gpt", "system_tag": "system"}
  }
}
```

从 `LLaMA-Factory/data` 启动训练，使 YAML 的 `dataset_dir: "."` 指向已注册的数据。两个配置使用 BF16、4-bit bitsandbytes 和 rank-16 LoRA。DPO 从 SFT 的 adapter 继续训练。

```bash
cd "$ST_LLAMA/data"
CUDA_VISIBLE_DEVICES=0 "$ST_TRAIN_ENV/bin/llamafactory-cli" train \
  "$ST_FT/configs/llama_factory_qwen3_8b_sft.yaml"
test -s saves/qwen3_8b/sft/adapter_config.json

CUDA_VISIBLE_DEVICES=0 "$ST_TRAIN_ENV/bin/llamafactory-cli" train \
  "$ST_FT/configs/llama_factory_qwen3_8b_dpo.yaml"
test -s saves/qwen3_8b/dpo/adapter_config.json
```

如训练显存不足，可先把对应 YAML 的 `cutoff_len` 从 4096 降到 3072。需要续训时使用该阶段输出目录下的 `checkpoint-N` 作为配置中的 `resume_from_checkpoint`。[LlamaFactory 安装](https://llamafactory.readthedocs.io/en/latest/getting_started/installation.html) · [数据集格式](https://llamafactory.readthedocs.io/en/latest/getting_started/data_preparation.html)

## 4. 在 vLLM 中启动 OpenAI 兼容服务

下面的安装命令使用支持 CUDA 12.9 的驱动。vLLM 使用独立虚拟环境。开始前确认训练进程已退出。[vLLM GPU 安装](https://docs.vllm.ai/en/latest/getting_started/installation/gpu/)

```bash
cd "$ST_ROOT"
export ST_VLLM_ENV=/root/autodl-tmp/vllm-env
.venv/bin/uv venv --python "$(command -v python3)" "$ST_VLLM_ENV"
.venv/bin/uv pip install --python "$ST_VLLM_ENV/bin/python" \
  "vllm==0.32.0" --extra-index-url https://wheels.vllm.ai/0.32.0/cu129 \
  --torch-backend=cu129
```

先选一种启动方式。直接加载 DPO LoRA 可以省去合并步骤。该 adapter 已包含从 SFT 延续的权重。

```bash
CUDA_VISIBLE_DEVICES=0 "$ST_VLLM_ENV/bin/vllm" serve Qwen/Qwen3-8B \
  --enable-lora --max-lora-rank 16 \
  --lora-modules "scholartree-qwen3-8b=$ST_LLAMA/data/saves/qwen3_8b/dpo" \
  --host 127.0.0.1 --port 8000 --dtype bfloat16 \
  --max-model-len 16384 --gpu-memory-utilization 0.92 --enforce-eager \
  --default-chat-template-kwargs '{"enable_thinking": false}'
```

如需导出合并模型，用原始 BF16 基座加载 DPO adapter。CPU 合并需要足够的内存和磁盘空间。[合并 LoRA](https://llamafactory.readthedocs.io/en/latest/getting_started/merge_lora.html) · [vLLM 服务参数](https://docs.vllm.ai/en/v0.32.0/cli/serve/)

```bash
cat > "$ST_FT/merge_qwen3_8b.yaml" <<EOF
model_name_or_path: Qwen/Qwen3-8B
adapter_name_or_path: $ST_LLAMA/data/saves/qwen3_8b/dpo
template: qwen3_nothink
export_dir: $ST_FT/qwen3-8b-merged
export_size: 5
export_device: cpu
export_legacy_format: false
EOF
"$ST_TRAIN_ENV/bin/llamafactory-cli" export "$ST_FT/merge_qwen3_8b.yaml"

CUDA_VISIBLE_DEVICES=0 "$ST_VLLM_ENV/bin/vllm" serve "$ST_FT/qwen3-8b-merged" \
  --served-model-name scholartree-qwen3-8b \
  --host 127.0.0.1 --port 8000 --dtype bfloat16 \
  --max-model-len 16384 --gpu-memory-utilization 0.92 --enforce-eager \
  --default-chat-template-kwargs '{"enable_thinking": false}'
```

在第二个终端用下面的命令确认模型注册成功。响应应包含 `scholartree-qwen3-8b`。

```bash
curl -fsS http://127.0.0.1:8000/v1/models
```

## 5. 运行 20 题三组消融评测

在第二个终端执行。RTX 4090 上将两套 BGE 检索模型放到 CPU，GPU 留给 vLLM。A100 有足够空余显存时，可给 vLLM 下调显存占用比例，并移除评测命令的 `CUDA_VISIBLE_DEVICES=""`，让 BGE 使用 GPU。

```bash
cd /root/autodl-tmp/ScholarTree
export HF_ENDPOINT=https://hf-mirror.com
export HF_HOME=/root/autodl-tmp/huggingface
CUDA_VISIBLE_DEVICES="" .venv/bin/python scripts/run_eval.py \
  --topics-file data/eval_topics.json \
  --concurrency 2 --mcp-mode in_process \
  --qwen-base-url http://127.0.0.1:8000/v1 --qwen-model scholartree-qwen3-8b \
  --output-dir outputs/autodl/eval
```

需要预检时，加 `--limit 2` 并使用单独的输出目录。正式评测使用完整的 20 个留出题目。三组共享题目、索引和工具，Flat 和 HET-API 读取 `.env` 的模型。HET-Qwen3-8B 的控制器通过 vLLM 决策，底层汇总和报告写作继续使用同一个 API 模型。

`eval_report.md` 和 `eval_summary.json` 给出平均总 token、平均每次工具调用 token、相对 Flat 的每步 token 降幅、工具调用次数、有效引用率及引用覆盖率。`eval_report.json` 保留逐题结果。每题先用端到端 token 除以工具调用次数（含对账），再对有调用的题目取平均。模型使用各自的 tokenizer。引用有效率检查引用标记能否定位到证据，覆盖率检查正文句子含有效引用的比例。
