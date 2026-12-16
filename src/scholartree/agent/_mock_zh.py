"""Chinese deterministic policy for the bundled ScholarTree demo."""

import re
from functools import partial
from typing import Any

from ._mock import (
    MockPolicy,
    _comparison,
    _cost_pair,
    _efficiency_topic,
    _markers,
    _other_benchmark,
    _passages,
    _preferred_rows,
    _quality_and_tokens,
    _reconciled_markdown,
    _rows,
    _table_evidence,
    mock_completion,
)
from .het_controller import observed_chunks
from .llm_client import ScriptedMockLLMClient

_END = "。！？.!?"


def _measurements(metrics: dict[str, Any]) -> str:
    if {"指标", "数值", "单位"} <= metrics.keys():
        return f"{metrics['指标']}为 {metrics['数值']}{metrics['单位']}"
    fields = []
    for key, value in metrics.items():
        if key in {"benchmark", "method"}:
            continue
        label = (
            key.replace("token", "Token")
            .replace("api", "API")
            .replace("f1", "F1")
            .replace("usd", "USD")
            .replace("pass@", "Pass@")
        )
        if label.endswith(" (%)"):
            fields.append(f"{label.removesuffix(' (%)')}为 {value}%")
        elif label.endswith(" (USD)"):
            fields.append(f"{label.removesuffix(' (USD)')}为 {value:g} 美元")
        else:
            fields.append(f"{label}为 {value}")
    return "，".join(fields)


def _describe(metrics: dict[str, Any]) -> str:
    return f"在 {metrics['benchmark']} 上，{metrics['method']} 的{_measurements(metrics)}"


def _leaf(observations: list[dict[str, Any]], branch_index: int) -> dict[str, Any]:
    items = []
    selected: set[str] = set()
    for observation in observations:
        sources = observed_chunks([observation]).values()
        for chunk_type in ("table", "text"):
            ranked = [
                source
                for source in sources
                if source["chunk_type"] == chunk_type and source["rerank_score"] > 0
            ]
            if branch_index and len(ranked) > 1:
                ranked = ranked[1:] + ranked[:1]
            source = next((entry for entry in ranked if entry["chunk_id"] not in selected), None)
            if source is None:
                continue
            selected.add(source["chunk_id"])
            if chunk_type == "table":
                items.extend(_table_evidence(source, _describe))
                continue
            # The bundled Chinese passages use full-width sentence punctuation.
            excerpt = re.split(r"(?<=[。！？])", source["content"], maxsplit=1)[0]
            items.append(
                {
                    "claim": excerpt.rstrip(_END),
                    "paper_id": source["paper_id"],
                    "source_chunk_id": source["chunk_id"],
                    "source_quote": excerpt,
                }
            )
    first_measurement = next((item["claim"] for item in items if "metric_table" in item), "")
    first_passage = next((item["claim"] for item in items if "metric_table" not in item), "")
    summary = "。".join(filter(None, (first_measurement, first_passage)))
    return {
        "action_type": "ConfirmLeaf",
        "reasoning": "提取可回查的实验表格和方法描述，压缩为叶节点证据。",
        "summary_h": f"{summary}。" if summary else "本轮检索未找到可引用的证据。",
        "extracted_evidence": items,
    }


def _quantitative(entries: list[dict[str, Any]], topic: str) -> str:
    rows = _preferred_rows(_rows(entries), topic)
    benchmark, metric, comparison = _comparison(rows, topic, chinese=True)
    if comparison:
        unit = "%" if ("%" in metric or "％" in metric) else ""
        values = "、".join(
            f"{item['metric_table']['method']} 为 {value:g}{unit} [{item['index']}]"
            for item, value in comparison
        )
        label = (
            metric.removesuffix(" (%)")
            .removesuffix(" (%，推算)")
            .replace("f1", "F1")
            .replace("pass@", "Pass@")
        )
        qualifier = (
            "合成数据中的"
            if any(item["metric_table"].get("数据来源") == "合成数据" for item, _ in comparison)
            else ""
        )
        return f"在{qualifier} {benchmark} 上，各配置报告的{label}为 {values}。"
    if rows:
        first = rows[0]
        return f"{first['claim'].rstrip(_END)} [{first['index']}]。"
    return f"现有材料主要提供方法层面的定性证据 {_markers(entries[:2])}。"


_MECHANISMS = {
    "2405.15793": ("调整智能体浏览代码时使用的交互接口", "交互接口"),
    "2407.01489": ("将代码定位与补丁生成拆分为独立阶段", "修复流程"),
    "2407.16741": ("提供供智能体执行动作的运行环境", "执行环境"),
    "2406.10252": ("依据综述提纲组织检索和写作", "写作流程"),
    "2401.18059": ("改变语料建立索引时的表示方式", "检索索引"),
    "2310.11511": ("协调检索和文本生成的时机", "解码阶段"),
}


def _cited(item: dict[str, Any]) -> str:
    return f"{item['claim'].rstrip(_END)} [{item['index']}]"


def _mechanisms(entries: list[dict[str, Any]], topic: str, *, summary: bool = False) -> str:
    passages = _passages(entries, topic)
    if not passages:
        return (
            "这些表格记录的是系统整体表现，尚需组件消融实验才能确定各阶段对结果的贡献 "
            f"{_markers(entries[:2])}。"
        )
    first = passages[0]
    if len(passages) < 2:
        return (
            f"{_cited(first)}。这一设计的独立贡献仍需在固定其他配置的组件消融实验中检验 "
            f"[{first['index']}]。"
        )
    second = passages[-1] if len(passages) > 2 and not summary else passages[1]
    first_scope = _MECHANISMS.get(first["paper_id"])
    second_scope = _MECHANISMS.get(second["paper_id"])
    sources = _markers([first, second])
    if summary and first_scope and second_scope:
        return (
            f"这些工作选择了不同的技术切入点，分别{first_scope[0]} [{first['index']}]，"
            f"以及{second_scope[0]} [{second['index']}]。若要比较两种设计的表现，"
            f"后续实验需要控制其余环节的配置 {sources}。"
        )
    first_stage = first_scope[1] if first_scope else "系统设计"
    second_stage = second_scope[1] if second_scope else "任务执行"
    return (
        f"{_cited(first)}。{_cited(second)}。这两种改动分别作用于{first_stage}和"
        f"{second_stage}，需要分别设计对照实验，才能判断各自对整体结果的贡献 {sources}。"
    )


def _benchmark_note(entries: list[dict[str, Any]], topic: str) -> str:
    outside = _other_benchmark(entries, topic, chinese=True)
    if outside:
        row, benchmark, peer = outside
        return (
            f"另一项实验则给出了不同范围的结果：{_cited(row)}。与 {benchmark} 合并统计前，"
            f"应先明确任务样本和测量尺度是否一致 {_markers([row, peer])}。"
        )
    sources = _markers((_preferred_rows(_rows(entries), topic) or entries)[:2])
    return f"后续可采用统一的模型和测量流程，以区分模型差异与方法差异的影响 {sources}。"


def _survey(context: dict[str, Any]) -> str:
    topic, evidence = context["topic"], context["evidence_registry"]
    lines = ["# " + " ".join(topic.splitlines()), "", "## 摘要", ""]
    intro = "## 1. 引言与研究背景"
    methods = "## 2. 核心研究方向与方法剖析"
    benchmarks = "## 3. 实验基准与综合对比"
    limitations = "## 4. 局限性与未来研究方向"
    if not evidence:
        return "\n\n".join(
            [
                "\n".join(lines).rstrip(),
                "当前检索结果不足以支撑可溯源的综述。",
                intro,
                "本综述聚焦于与研究问题直接相关的证据。",
                methods,
                "证据不足以开展方法对比。",
                benchmarks,
                "当前没有可比的评测结果。",
                limitations,
                "仍需补充检索以确认可支持的结论。",
            ]
        )
    rows = _rows(evidence)
    anchor = _markers((_preferred_rows(rows, topic) or evidence)[:2])
    lines += [
        f"{_quantitative(evidence, topic)} 综合来看，实验记录适合比较已评测的具体配置，"
        f"而跨论文结论还需要结合模型、任务和测量口径来解释 {anchor}。"
        + _mechanisms(evidence, topic, summary=True),
        "",
        intro,
        "",
        f"本综述从方法设计与实验评测两个方向展开，按各论文的原始设置解释结果 {anchor}。",
        "",
        methods,
    ]
    for section in context["sections"]:
        entries = [item for item in evidence if item["node_id"] == section["node_id"]]
        if not entries:
            continue
        heading = section["sub_topic"].removeprefix(f"{topic} — ")
        quantitative = f"{_quantitative(entries, topic)}{_benchmark_note(entries, topic)}"
        mechanisms = _mechanisms(entries, topic)
        first, second = (
            (quantitative, mechanisms) if "基准测试" in heading else (mechanisms, quantitative)
        )
        lines += [
            "",
            f"### {'检索证据与方法分析' if heading == topic else heading}",
            "",
            first,
            "",
            second,
        ]

    lines += [
        "",
        benchmarks,
        "",
        f"对齐结果按基准分组，保留原有单位和数据来源，以免将不同数据划分上的解决率、"
        f"准确率增益与引用质量视作同一种指标 {anchor}。"
        if rows
        else f"当前证据缺少足够的实验表格，定量对齐仍需补充原始数据 {anchor}。",
    ]
    lines += _reconciled_markdown(context, columns=("方法", "论文", "实验指标", "来源"))
    cost, peer = _cost_pair(
        rows, topic, cost="平均 api 成本 (usd)", tokens="平均 token 用量", rate="解决率 (%)"
    )
    token_examples = _quality_and_tokens(rows, topic, "引用 f1", "输入 token 数")
    if cost and _efficiency_topic(topic):
        m = cost["metric_table"]
        contrast = ""
        if peer:
            other = peer["metric_table"]
            contrast = (
                f"同一名称的评测划分上，{other['method']} 的解决率为 "
                f"{other['解决率 (%)']:g}%，平均 API 成本为 "
                f"{other['平均 api 成本 (usd)']:g} 美元 [{peer['index']}]。"
                f"两组记录的模型与方法配置同时变化，因而难以分辨各因素对效率的贡献 "
                f"{_markers([cost, peer])}。"
            )
        lines += [
            "",
            f"{m['method']} 在 {m['benchmark']} 上的解决率为 {m['解决率 (%)']:g}%，"
            f"每题平均用量为 {m['平均 token 用量']:,} Token，平均 API 成本为 "
            f"{m['平均 api 成本 (usd)']:g} 美元 [{cost['index']}]。{contrast}"
            f"若要据此比较效率，后续实验应为各方法统一数据划分、预算与计价方式，"
            f"并同时报告解决率与用量 [{cost['index']}]。",
        ]
    elif token_examples and _efficiency_topic(topic):
        first, second = token_examples
        a, b = first["metric_table"], second["metric_table"]
        sources = _markers(token_examples)
        lines += [
            "",
            f"在综述问答的合成示例中，{a['method']}的引用 F1 为 {a['引用 f1']:g}，"
            f"使用 {a['输入 token 数']:,} 个输入 Token，{b['method']}对应的数值为 "
            f"{b['引用 f1']:g} 和 {b['输入 token 数']:,} 个输入 Token {sources}。"
            f"这一示例演示了如何共同报告引用质量与资源消耗 {sources}。"
            f"实际差异仍需在同一独立标注语料上重复评测两种方法才能确定 {sources}。",
        ]
    lines += [
        "",
        limitations,
        "",
        f"基准划分、基础模型与指标定义的差异限制了结论的外推范围 {anchor}。"
        f"未来研究可在统一模型与预算下进行组件消融，预先约定评分规则，并报告"
        f"多次运行的不确定性，以区分架构、评测设置和计算资源各自的影响 {anchor}。",
    ]
    return "\n".join(lines)


def _join_summaries(summaries: list[str]) -> str:
    return "\n".join(summaries)


_CHINESE = MockPolicy(
    branches=("基准测试指标与定量结果对比", "方法架构与局限性"),
    focuses=(
        ("解决率与评测设置", "基准数据集与测量指标", "不同模型的定量实验结果"),
        ("架构设计与执行流程", "代表性方法及机制", "评估范围与结果来源"),
    ),
    split_reasoning="将研究拆为定量结果和方法设计两条线索。",
    search_reasoning="检索与当前问题相关的论文段落和实验表格。",
    leaf=_leaf,
    survey=_survey,
    join_summaries=_join_summaries,
)


class ChineseScriptedMockLLMClient(ScriptedMockLLMClient):
    def __init__(self, *, simulate_invalid_action: bool = False) -> None:
        super().__init__(
            partial(
                mock_completion, simulate_invalid_action=simulate_invalid_action, policy=_CHINESE
            )
        )
