"""Hierarchical evidence trees with node-local tool observations."""

from copy import deepcopy
from typing import Any, Literal, Self
from uuid import uuid4

from pydantic import BaseModel, ConfigDict, Field, model_validator

BranchScope = Literal["core", "focused"]


class _StrictModel(BaseModel):
    model_config = ConfigDict(strict=True, extra="forbid")


class EvidenceItem(_StrictModel):
    evidence_id: str = Field(default_factory=lambda: f"ev_{uuid4().hex[:8]}")
    claim: str
    metric_table: dict[str, Any] = Field(default_factory=dict)
    paper_id: str
    paper_title: str = ""
    year: int | None = None
    source_chunk_id: str
    source_quote: str = ""


class HETNode(_StrictModel):
    node_id: str
    sub_topic: str
    branch_scope: BranchScope = "core"
    depth: int = Field(default=0, ge=0)
    parent_id: str | None = None
    prev_sibling_id: str | None = None
    children_ids: list[str] = Field(default_factory=list)
    summary_h: str = ""
    evidence_e: list[EvidenceItem] = Field(default_factory=list)
    local_observations: list[dict[str, Any]] = Field(default_factory=list)
    status: Literal["exploring", "split", "leaf_confirmed", "aborted"] = "exploring"
    tool_calls_count: int = Field(default=0, ge=0)
    token_usage: int = Field(default=0, ge=0)


class ControllerAction(_StrictModel):
    action_type: Literal["ToolCall", "SplitSubTopics", "ConfirmLeaf", "Abort"]
    reasoning: str
    tool_name: str | None = None
    tool_args: dict[str, Any] = Field(default_factory=dict)
    sub_topics: list[str] = Field(default_factory=list)
    sub_topic_scopes: list[BranchScope] = Field(default_factory=list)
    summary_h: str | None = None
    extracted_evidence: list[EvidenceItem] = Field(default_factory=list)
    abort_reason: str | None = None

    @model_validator(mode="after")
    def validate_action_fields(self) -> Self:
        match self.action_type:
            case "ToolCall":
                if not (self.tool_name or "").strip():
                    raise ValueError("ToolCall requires a non-empty tool_name")
            case "SplitSubTopics":
                if len(self.sub_topics) < 2 or any(not topic.strip() for topic in self.sub_topics):
                    raise ValueError("SplitSubTopics requires at least two non-empty sub_topics")
                if self.sub_topic_scopes and len(self.sub_topic_scopes) != len(self.sub_topics):
                    raise ValueError("sub_topic_scopes must match the length of sub_topics")
            case "ConfirmLeaf":
                if not (self.summary_h or "").strip():
                    raise ValueError("ConfirmLeaf requires a non-empty summary_h")
            case "Abort":
                if not (self.abort_reason or "").strip():
                    raise ValueError("Abort requires a non-empty abort_reason")
        return self


class HETTree(_StrictModel):
    topic: str
    root_id: str = "N0"
    nodes: dict[str, HETNode] = Field(default_factory=dict)

    @classmethod
    def create_root(cls, topic: str) -> Self:
        root = HETNode(node_id="N0", sub_topic=topic)
        return cls(topic=topic, root_id=root.node_id, nodes={root.node_id: root})

    def _exploring_node(self, node_id: str) -> HETNode:
        node = self.nodes[node_id]
        if node.status != "exploring":
            raise ValueError(f"Node {node_id} is {node.status} and cannot be updated")
        return node

    def split_node(
        self, node_id: str, sub_topics: list[str], scopes: list[BranchScope] | None = None
    ) -> list[HETNode]:
        parent = self._exploring_node(node_id)
        if len(sub_topics) < 2 or any(not topic.strip() for topic in sub_topics):
            raise ValueError("A split requires at least two non-empty sub_topics")
        if scopes and len(scopes) != len(sub_topics):
            raise ValueError("scopes must match the length of sub_topics")

        children = [
            HETNode(
                node_id=f"{node_id}.{index}",
                sub_topic=topic,
                branch_scope=scopes[index - 1] if scopes else "core",
                depth=parent.depth + 1,
                parent_id=node_id,
                prev_sibling_id=f"{node_id}.{index - 1}" if index > 1 else None,
            )
            for index, topic in enumerate(sub_topics, start=1)
        ]
        if any(child.node_id in self.nodes for child in children):
            raise ValueError(f"Node {node_id} already has child IDs in use")
        self.nodes.update((child.node_id, child) for child in children)
        parent.children_ids = [child.node_id for child in children]
        parent.status = "split"
        parent.local_observations.clear()
        return children

    def record_observation(
        self, node_id: str, tool_name: str, tool_args: dict[str, Any], result: Any, tokens: int = 0
    ) -> None:
        node = self._exploring_node(node_id)
        if type(tokens) is not int or tokens < 0:
            raise ValueError("tokens must be a non-negative integer")
        node.local_observations.append(
            deepcopy({"tool_name": tool_name, "tool_args": tool_args, "result": result})
        )
        node.tool_calls_count += 1
        node.token_usage += tokens

    def confirm_leaf(self, node_id: str, summary_h: str, evidence: list[EvidenceItem]) -> HETNode:
        node = self._exploring_node(node_id)
        if not summary_h.strip():
            raise ValueError("A confirmed leaf requires a non-empty summary_h")
        node.evidence_e = [item.model_copy(deep=True) for item in evidence]
        node.summary_h = summary_h
        node.status = "leaf_confirmed"
        node.local_observations.clear()
        return node

    def abort_node(self, node_id: str, reason: str) -> HETNode:
        node = self._exploring_node(node_id)
        reason = " ".join(reason.split())
        if not reason:
            raise ValueError("An aborted node requires a non-empty reason")
        node.summary_h = f"Aborted: {reason[:240]}"
        node.status = "aborted"
        node.local_observations.clear()
        return node

    def reopen_node(self, node_id: str) -> HETNode:
        """Reset a finished leaf or aborted node back to exploring for a bounded backtrack."""
        node = self.nodes[node_id]
        if node.status not in {"leaf_confirmed", "aborted"}:
            raise ValueError(f"Node {node_id} is {node.status} and cannot be reopened")
        node.status = "exploring"
        node.tool_calls_count = 0
        node.summary_h = ""
        node.evidence_e.clear()
        node.local_observations.clear()
        return node

    def get_isolated_context(self, node_id: str) -> dict[str, Any]:
        node = self.nodes[node_id]
        parent = self.nodes.get(node.parent_id) if node.parent_id is not None else None
        sibling = self.nodes.get(node.prev_sibling_id) if node.prev_sibling_id is not None else None
        return {
            "node_id": node.node_id,
            "sub_topic": node.sub_topic,
            "depth": node.depth,
            "summary_h": node.summary_h,
            "parent_summary": parent.summary_h if parent else "",
            "prev_sibling_summary": sibling.summary_h if sibling else "",
            "local_observations": deepcopy(node.local_observations),
        }

    def get_citation_registry(self) -> dict[str, EvidenceItem]:
        """Index every evidence ID and use the first item as each paper's lookup."""
        registry: dict[str, EvidenceItem] = {}
        for node in self.nodes.values():
            if node.status in {"leaf_confirmed", "split"}:
                for item in node.evidence_e:
                    registry.setdefault(item.evidence_id, item.model_copy(deep=True))
        for item in list(registry.values()):
            registry.setdefault(item.paper_id, item)
        return registry
