"""Async facade for in-process calls and real MCP stdio sessions."""

from __future__ import annotations

import asyncio
import json
import os
import sys
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import TYPE_CHECKING, Any, Literal

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client
from mcp.types import TextContent

if TYPE_CHECKING:
    from pathlib import Path

    from scholartree.rag.hybrid_retriever import HybridRetriever

_LIST_RESULTS = frozenset(
    {"search_arxiv_metadata", "hybrid_search_fulltext", "fetch_arxiv_fulltext"}
)


class MCPToolBus:
    """Call ScholarTree tools with the same data shapes in both transport modes."""

    def __init__(
        self,
        mode: Literal["in_process", "stdio"] = "in_process",
        *,
        retriever: HybridRetriever | None = None,
        stdio_env: dict[str, str] | None = None,
        index_dir: Path | None = None,
    ) -> None:
        if mode not in {"in_process", "stdio"}:
            raise ValueError(f"Unsupported MCP tool bus mode: {mode}")
        if retriever is not None and mode != "in_process":
            raise ValueError("A local retriever requires the in-process MCP tool bus.")
        self.mode = mode
        self._retriever = retriever
        self._index_dir = index_dir.resolve() if index_dir is not None else None
        self._stdio_env = dict(stdio_env or {})
        if mode == "stdio" and self._index_dir is not None:
            self._stdio_env["INDEX_DIR"] = str(self._index_dir)

    @classmethod
    def for_sample_index(
        cls, index_dir: Path, mode: Literal["in_process", "stdio"] = "in_process"
    ) -> MCPToolBus:
        """Use the bundled corpus for scripted runs, independently of live retrieval settings."""
        if mode == "stdio":
            return cls(
                mode=mode,
                stdio_env={
                    "INDEX_DIR": str(index_dir.resolve()),
                    "EMBEDDING_BACKEND": "tfidf",
                    "RERANKER_BACKEND": "lexical",
                },
            )
        from scholartree.rag.hybrid_retriever import local_index_lock

        from .scholar_server import _get_retriever

        with local_index_lock(index_dir):
            retriever = _get_retriever(str(index_dir.resolve()), "tfidf", "lexical")
        return cls(retriever=retriever)

    @asynccontextmanager
    async def _stdio_session(self) -> AsyncIterator[ClientSession]:
        server = StdioServerParameters(
            command=sys.executable,
            args=["-m", "scholartree.mcp_server.scholar_server"],
            env={**os.environ, **self._stdio_env},
        )
        async with (
            stdio_client(server) as (reader, writer),
            ClientSession(reader, writer) as session,
        ):
            await session.initialize()
            yield session

    async def call_tool(self, tool_name: str, tool_args: dict[str, Any]) -> Any:
        if self.mode == "in_process":
            from .scholar_server import (
                TOOL_FUNCTIONS,
                _search_configured_local_index,
                search_local_index,
            )

            if tool_name == "hybrid_search_fulltext":
                if self._retriever is not None:
                    return await asyncio.to_thread(search_local_index, self._retriever, **tool_args)
                if self._index_dir is not None:
                    return await asyncio.to_thread(
                        _search_configured_local_index, index_dir=self._index_dir, **tool_args
                    )

            function = TOOL_FUNCTIONS.get(tool_name)
            if function is None:
                raise ValueError(f"Unknown ScholarTree tool: {tool_name}")
            return await asyncio.to_thread(function, **tool_args)

        async with self._stdio_session() as session:
            result = await session.call_tool(tool_name, tool_args)
        texts = [block.text for block in result.content if isinstance(block, TextContent)]
        if result.isError:
            raise RuntimeError("\n".join(texts) or f"MCP tool {tool_name} failed")
        structured = getattr(result, "structuredContent", None)
        if structured is not None:
            return structured["result"] if tool_name in _LIST_RESULTS else structured

        # MCP SDK releases predating structured output expose JSON in text blocks.
        values = [json.loads(text) for text in texts]
        if tool_name in _LIST_RESULTS:
            return values[0] if len(values) == 1 and isinstance(values[0], list) else values
        return values[0]

    async def list_tools(self) -> list[dict[str, Any]]:
        if self.mode == "in_process":
            from .scholar_server import mcp

            tools = await mcp.list_tools()
        else:
            async with self._stdio_session() as session:
                tools = (await session.list_tools()).tools
        return [tool.model_dump(mode="json", by_alias=True, exclude_none=True) for tool in tools]
