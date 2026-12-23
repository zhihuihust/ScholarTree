"""FastAPI entry point for ScholarTree's local bilingual UI."""

import asyncio
import hashlib
import html
import json
import logging
import os
import re
import secrets
import sysconfig
from collections.abc import AsyncGenerator, Awaitable, Callable
from contextlib import AsyncExitStack, aclosing, suppress
from functools import cache, partial
from pathlib import Path
from time import monotonic
from typing import Annotated, Any, Literal
from uuid import uuid4

import httpx
from fastapi import Depends, FastAPI, Request, Response
from fastapi.exceptions import RequestValidationError
from fastapi.responses import HTMLResponse, JSONResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field, StringConstraints, field_validator
from starlette.middleware.trustedhost import TrustedHostMiddleware

from scholartree.agent._mock_zh import ChineseScriptedMockLLMClient
from scholartree.agent.graph import run_scholartree
from scholartree.agent.llm_client import (
    DISABLED_THINKING,
    OpenAICompatibleClient,
    ScriptedMockLLMClient,
    supports_thinking_control,
)
from scholartree.agent.research_trace import EventCallback, merge_papers
from scholartree.baseline.flat_agent import run_flat_baseline
from scholartree.config import Settings
from scholartree.mcp_server.client import MCPToolBus
from scholartree.rag.chunker import chunk_paper, load_sample_papers
from scholartree.rag.hybrid_retriever import HybridRetriever, local_index_lock

from .storage import APIConfig, ModelProfile, Storage, timestamp

_STATIC = Path(__file__).with_name("static")
_REPO_DATA = Path(__file__).resolve().parents[3] / "data"
_DATA = _REPO_DATA if _REPO_DATA.is_dir() else Path("data")
_COOKIE = "scholartree_session"
_GUEST_COOKIE = "scholartree_guest"
_GUEST_MAX_AGE = 30 * 24 * 3600
_GUEST_TOKEN_RE = re.compile(r"^[A-Za-z0-9_-]{22,128}$")
_STREAM = "application/x-ndjson"
_LOG = logging.getLogger(__name__)
_PROVIDERS = {
    "deepseek": {"base_url": "https://api.deepseek.com", "model": "deepseek-chat"},
    "openai": {"base_url": "https://api.openai.com/v1", "model": "gpt-4.1-mini"},
    "anthropic": {"base_url": "https://api.anthropic.com/v1", "model": "claude-sonnet-4-5"},
    "google": {
        "base_url": "https://generativelanguage.googleapis.com/v1beta/openai",
        "model": "gemini-2.5-flash",
    },
    "qwen": {
        "base_url": "https://dashscope.aliyuncs.com/compatible-mode/v1",
        "model": "qwen-plus",
    },
    "zhipu": {"base_url": "https://open.bigmodel.cn/api/paas/v4", "model": "glm-4-plus"},
    "moonshot": {"base_url": "https://api.moonshot.cn/v1", "model": "kimi-k2.5"},
    "minimax": {"base_url": "https://api.minimaxi.com/v1", "model": "MiniMax-M1"},
    "doubao": {
        "base_url": "https://ark.cn-beijing.volces.com/api/v3",
        "model": "doubao-1-5-pro-32k-250115",
    },
    "siliconflow": {
        "base_url": "https://api.siliconflow.cn/v1",
        "model": "deepseek-ai/DeepSeek-V3",
    },
    "openrouter": {"base_url": "https://openrouter.ai/api/v1", "model": "openai/gpt-4.1-mini"},
    "custom": {"base_url": "", "model": ""},
}
_TOPICS = {
    "en": [
        "Compare SWE-agent, Agentless and OpenHands on SWE-bench Lite and token cost",
        "How do RAPTOR and Self-RAG improve retrieval-augmented generation?",
        "How does AutoSurvey plan literature reviews and evaluate citation quality?",
        "How is deep learning used for arrhythmia detection in Holter and ambulatory ECG?",
    ],
    "zh": [
        "比较 SWE-agent、Agentless 与 OpenHands 在 SWE-bench Lite 上的解决率与 Token 成本",
        "RAPTOR 与 Self-RAG 如何改进检索增强生成？",
        "AutoSurvey 如何规划学术综述并评估引用质量？",
        "深度学习如何用于动态心电图（Holter ECG）的心律失常检测？",
    ],
}

Language = Literal["zh", "en"]
MCPMode = Literal["in_process", "stdio"]
Trimmed = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)]
Username = Annotated[str, StringConstraints(strip_whitespace=True, min_length=2, max_length=40)]


class Credentials(BaseModel):
    username: Username
    password: str = Field(min_length=1, max_length=256)

    @field_validator("username")
    @classmethod
    def normalize_username(cls, value: str) -> str:
        if any(not char.isalnum() and char not in "._-" for char in value):
            raise ValueError("Invalid username characters")
        return value.casefold()


class Registration(Credentials):
    password: str = Field(min_length=8, max_length=256)
    display_name: str | None = Field(default=None, max_length=80)


class ProviderTarget(BaseModel):
    api_key: str | None = Field(default=None, max_length=4096)
    base_url: Trimmed = Field(max_length=2048)
    model: Trimmed = Field(max_length=256)
    disable_thinking: bool = True

    @field_validator("base_url")
    @classmethod
    def normalize_base_url(cls, value: str) -> str:
        try:
            url = httpx.URL(value)
        except httpx.InvalidURL as error:
            raise ValueError("Provide an HTTP(S) API base URL") from error
        if (
            url.scheme not in {"http", "https"}
            or not url.host
            or url.userinfo
            or url.query
            or url.fragment
        ):
            raise ValueError("Provide an HTTP(S) API base URL")
        return str(url).rstrip("/")


class ProviderSettings(ProviderTarget):
    provider: Trimmed = Field(max_length=40)
    clear_api_key: bool = False


class ProfileSettings(ProviderSettings):
    profile_id: Trimmed | None = None
    name: Trimmed = Field(max_length=120)
    activate: bool = False


class ConnectionTarget(ProviderTarget):
    profile_id: Trimmed | None = None
    use_saved_key: bool = True


class ResearchRequest(BaseModel):
    topic: Trimmed = Field(max_length=1500)
    language: Language = "en"
    mock: bool = False
    compare: bool = True
    mcp_mode: MCPMode = "in_process"
    max_depth: int = Field(default=4, ge=1, le=4)
    profile_id: Trimmed | None = None


class _ResearchStream(StreamingResponse):
    """Release the reservation even if disconnected before the first iteration."""

    def __init__(self, body: AsyncGenerator[str, None], release: Callable[[], Awaitable[None]]):
        super().__init__(body, media_type=_STREAM, headers={"X-Accel-Buffering": "no"})
        self._body = body
        self._release = release

    async def __call__(self, scope, receive, send) -> None:
        try:
            async with aclosing(self._body):
                await super().__call__(scope, receive, send)
        finally:
            await self._release()


def _env_int(name: str, default: int) -> int:
    try:
        value = int(os.getenv(name, ""))
    except ValueError:
        return default
    return value if value > 0 else default


def _error(status: int, code: str, message: str) -> JSONResponse:
    return JSONResponse({"error_code": code, "message": message}, status_code=status)


def _session_profile(request: Request, response: Response, user: dict, token: str) -> dict:
    response.set_cookie(
        _COOKIE, token, httponly=True, samesite="lax", secure=request.url.scheme == "https"
    )
    return user


def _effective_settings(storage: Storage, owner: str) -> tuple[APIConfig, str]:
    saved = storage.get_api_settings(owner)
    if saved is not None:
        return saved, "saved"
    env = Settings()
    key = env.openai_api_key.get_secret_value().strip() if env.openai_api_key else ""
    if not key and not env.openai_base_url and "llm_model" not in env.model_fields_set:
        preset = _PROVIDERS["deepseek"]
        return APIConfig("deepseek", preset["base_url"], preset["model"], ""), "none"
    base_url = (env.openai_base_url or _PROVIDERS["openai"]["base_url"]).rstrip("/")
    provider = next(
        (name for name, preset in _PROVIDERS.items() if preset["base_url"] == base_url),
        "custom",
    )
    return APIConfig(provider, base_url, env.llm_model, key), "env"


def _public_settings(config: APIConfig, source: str) -> dict[str, Any]:
    key = config.api_key
    return {
        "provider": config.provider,
        "base_url": config.base_url,
        "model": config.model,
        "disable_thinking": config.disable_thinking,
        "has_api_key": bool(key),
        "api_key_masked": ("••••" + (key[-4:] if len(key) > 8 else "")) if key else "",
        "source": source,
    }


def _public_profile(profile: ModelProfile) -> dict[str, Any]:
    fields = _public_settings(profile, "saved")
    del fields["source"]
    return dict(
        fields, profile_id=profile.profile_id, name=profile.name, is_active=profile.is_active
    )


def _profile_not_found() -> JSONResponse:
    return _error(404, "PROFILE_NOT_FOUND", "Model profile not found.")


@cache
def _showcases() -> dict[str, dict[str, Any]]:
    path = Path(__file__).resolve().parents[3] / "data" / "showcase_runs.json"
    if not path.is_file():
        path = Path(sysconfig.get_path("data")) / "share/scholartree/showcase_runs.json"
    return {run["showcase_id"]: run for run in json.loads(path.read_text(encoding="utf-8"))}


def _demo_retriever(language: Language, index_dir: Path) -> HybridRetriever:
    with local_index_lock(index_dir):
        retriever = HybridRetriever(
            index_dir, embedding_backend="tfidf", reranker_backend="lexical"
        )
        if retriever.chunk_count == 0:
            retriever.index_chunks(
                [chunk for paper in load_sample_papers(language) for chunk in chunk_paper(paper)]
            )
    return retriever


async def _demo_bus(language: Language, mode: MCPMode) -> MCPToolBus:
    index_dir = (_DATA / ("index_zh" if language == "zh" else "index")).resolve()
    retriever = await asyncio.to_thread(_demo_retriever, language, index_dir)
    if mode == "in_process":
        return MCPToolBus(retriever=retriever)
    return MCPToolBus(
        mode="stdio",
        stdio_env={
            "INDEX_DIR": str(index_dir),
            "EMBEDDING_BACKEND": "tfidf",
            "RERANKER_BACKEND": "lexical",
            "ANONYMIZED_TELEMETRY": "false",
        },
    )


def _local_index_dir() -> Path:
    override = os.getenv("INDEX_DIR", "")
    return Path(override) if override.strip() else _DATA / "index"


def _ensure_local_index(index_dir: Path) -> None:
    snapshot = index_dir / "bm25_corpus.json"
    # The retriever writes a compact [] snapshot when it first opens an empty index.
    with suppress(FileNotFoundError):
        if snapshot.is_file() and snapshot.stat().st_size > len(b"[]"):
            return
    _demo_retriever("en", index_dir)


def _index_counts(index_dir: Path) -> dict[str, int]:
    # The retriever publishes this snapshot atomically after updating the index.
    try:
        chunks = json.loads((index_dir / "bm25_corpus.json").read_bytes())
        return {"papers": len({chunk["paper_id"] for chunk in chunks}), "chunks": len(chunks)}
    except (OSError, ValueError, TypeError, KeyError):
        return {"papers": 0, "chunks": 0}


async def _run_research(
    data: ResearchRequest,
    config: APIConfig | None,
    on_stage: Callable[[str], None] | None,
    on_event: EventCallback | None = None,
    on_survey: EventCallback | None = None,
) -> dict[str, Any]:
    async with AsyncExitStack() as stack:
        if config is None:
            llm = (
                ChineseScriptedMockLLMClient() if data.language == "zh" else ScriptedMockLLMClient()
            )
            bus = await _demo_bus(data.language, data.mcp_mode)
        else:
            llm = OpenAICompatibleClient(
                api_key=config.api_key,
                base_url=config.base_url,
                model=config.model,
                disable_thinking=config.disable_thinking,
            )
            stack.push_async_callback(llm.aclose)
            bus = MCPToolBus(mode=data.mcp_mode, index_dir=_local_index_dir())
        options = {"llm_client": llm, "tool_bus": bus, "language": data.language}
        max_nodes, max_steps = {3: (24, 18), 4: (24, 20)}.get(data.max_depth, (12, 12))
        report = await run_scholartree(
            data.topic,
            max_depth=data.max_depth,
            max_nodes=max_nodes,
            max_steps=max_steps,
            enable_llm_critic=config is not None,
            on_stage=on_stage,
            on_event=on_event,
            **options,
        )
        het = report.model_dump(mode="json", exclude={"trace_events", "retrieved_papers"})
        if on_survey is not None:
            on_survey(het)
        papers = {paper["paper_id"]: paper for paper in report.retrieved_papers}
        if data.compare and on_stage:
            on_stage("compare")
        flat = (
            await run_flat_baseline(data.topic, on_papers=partial(merge_papers, papers), **options)
            if data.compare
            else None
        )

    het_tokens = report.metrics["total_tokens"]
    flat_tokens = flat["metrics"]["total_tokens"] if flat else None
    return {
        "run_id": uuid4().hex,
        "created_at": timestamp(),
        "language": data.language,
        "mode": "demo" if data.mock else "api",
        "topic": data.topic,
        "het": het,
        "trace_events": report.trace_events,
        "retrieved_papers": list(papers.values()),
        "flat": flat,
        "token_reduction_pct": 100 * (flat_tokens - het_tokens) / flat_tokens
        if flat_tokens
        else None,
        "token_accounting": "mock_character_estimate"
        if data.mock
        else "provider_usage_with_estimate_if_missing",
    }


def _valid_guest_token(token: str | None) -> bool:
    return bool(token and _GUEST_TOKEN_RE.fullmatch(token))


def _guest_owner_key(token: str) -> str:
    digest = hashlib.sha256(token.encode("utf-8")).hexdigest()[:32]
    return f"guest:{digest}"


def _build_home_html() -> str:
    raw = (_STATIC / "index.html").read_text(encoding="utf-8")
    links: list[str] = []
    if icp := os.getenv("SCHOLARTREE_ICP_BEIAN", "").strip():
        links.append(
            '<a href="https://beian.miit.gov.cn/" target="_blank" '
            f'rel="noopener noreferrer">{html.escape(icp)}</a>'
        )
    if mps := os.getenv("SCHOLARTREE_MPS_BEIAN", "").strip():
        code = os.getenv("SCHOLARTREE_MPS_BEIAN_CODE", "").strip()
        mps_url = (
            f"https://beian.mps.gov.cn/#/query/webSearch?code={html.escape(code)}"
            if code
            else "https://beian.mps.gov.cn/"
        )
        links.append(
            f'<a href="{mps_url}" target="_blank" '
            f'rel="noopener noreferrer">{html.escape(mps)}</a>'
        )
    sep = '<span class="footer-sep" aria-hidden="true">·</span>'
    footer = f'<footer class="site-footer">{sep.join(links)}</footer>' if links else ""
    return raw.replace("<!--ICP_FOOTER-->", footer, 1)


def create_app(db_path: Path | None = None) -> FastAPI:
    storage = Storage(
        db_path or Path(os.getenv("SCHOLARTREE_WEB_DB", str(_DATA / "web_app.sqlite")))
    )
    max_per_owner = _env_int("SCHOLARTREE_MAX_CONCURRENT_PER_OWNER", 2)
    max_total = _env_int("SCHOLARTREE_MAX_CONCURRENT_TOTAL", 4)
    guard_lock = asyncio.Lock()
    active_total = 0
    active_by_owner: dict[str, int] = {}
    idempotency: dict[tuple[str, str], dict[str, Any]] = {}

    home_html = _build_home_html()
    app = FastAPI(title="ScholarTree", docs_url=None, redoc_url=None)
    hosts = os.getenv("SCHOLARTREE_WEB_HOSTS", "localhost,127.0.0.1,testserver")
    app.add_middleware(
        TrustedHostMiddleware, allowed_hosts=[host.strip() for host in hosts.split(",")]
    )
    app.mount("/static", StaticFiles(directory=_STATIC), name="static")

    @app.middleware("http")
    async def protect_browser_requests(request: Request, call_next):
        if request.method in {"POST", "PUT", "PATCH", "DELETE"}:
            origin = request.headers.get("origin")
            if origin is not None and origin != str(request.base_url).rstrip("/"):
                return _error(403, "ORIGIN_FORBIDDEN", "Request origin does not match this server.")
        cookie = request.cookies.get(_GUEST_COOKIE)
        request.state.guest_token = cookie if _valid_guest_token(cookie) else None
        request.state.issue_guest_cookie = False
        response = await call_next(request)
        if request.state.issue_guest_cookie and request.state.guest_token:
            response.set_cookie(
                _GUEST_COOKIE,
                request.state.guest_token,
                max_age=_GUEST_MAX_AGE,
                httponly=True,
                samesite="lax",
                secure=request.url.scheme == "https",
            )
        if request.url.path == "/":
            response.headers["Content-Security-Policy"] = (
                "default-src 'self'; object-src 'none'; frame-ancestors 'none'; base-uri 'none'"
            )
        if request.url.path.startswith("/static/") and request.query_params.get("v"):
            response.headers["Cache-Control"] = "public, max-age=31536000, immutable"
        elif request.url.path == "/" or request.url.path.startswith(("/api/", "/static/")):
            response.headers["Cache-Control"] = "no-store, max-age=0"
        return response

    @app.exception_handler(RequestValidationError)
    async def invalid_request(_: Request, error: RequestValidationError) -> JSONResponse:
        # Validation errors can include submitted passwords and API keys in their raw input.
        fields = list(dict.fromkeys(str(item["loc"][-1]) for item in error.errors() if item["loc"]))
        return JSONResponse(
            {
                "error_code": "INVALID_INPUT",
                "message": "Check the submitted fields.",
                "fields": fields,
            },
            status_code=422,
        )

    def current_user(request: Request) -> dict[str, Any] | None:
        return storage.session_user(request.cookies.get(_COOKIE))

    def ensure_guest_token(request: Request) -> str:
        token = getattr(request.state, "guest_token", None)
        if not _valid_guest_token(token):
            token = secrets.token_urlsafe(32)
            request.state.guest_token = token
            request.state.issue_guest_cookie = True
        return token

    def owner_key(request: Request, user: dict | None = Depends(current_user)) -> str:
        if user is not None:
            return f"user:{user['id']}"
        return _guest_owner_key(ensure_guest_token(request))

    @app.get("/", include_in_schema=False)
    def home(request: Request) -> HTMLResponse:
        if current_user(request) is None:
            ensure_guest_token(request)
        return HTMLResponse(home_html)

    @app.post("/api/auth/register", status_code=201)
    def register(data: Registration, request: Request, response: Response):
        display_name = (data.display_name or "").strip() or data.username
        result = storage.register(data.username, data.password, display_name)
        if result is None:
            return _error(409, "USERNAME_TAKEN", "That username is already registered.")
        if token := request.cookies.get(_COOKIE):
            storage.logout(token)
        return _session_profile(request, response, *result)

    @app.post("/api/auth/login")
    def login(data: Credentials, request: Request, response: Response):
        result = storage.login(data.username, data.password)
        if result is None:
            return _error(401, "INVALID_CREDENTIALS", "Check your username and password.")
        if token := request.cookies.get(_COOKIE):
            storage.logout(token)
        return _session_profile(request, response, *result)

    @app.post("/api/auth/logout")
    def logout(request: Request, response: Response):
        if token := request.cookies.get(_COOKIE):
            storage.logout(token)
        response.delete_cookie(_COOKIE, httponly=True, samesite="lax")
        return {"authenticated": False}

    @app.get("/api/auth/me")
    def me(user: dict | None = Depends(current_user)):
        return {"authenticated": bool(user), "user": user}

    @app.get("/api/settings")
    def get_settings(owner: str = Depends(owner_key)):
        return _public_settings(*_effective_settings(storage, owner))

    @app.get("/api/settings/providers")
    def providers():
        return _PROVIDERS

    @app.post("/api/settings")
    def save_settings(data: ProviderSettings, owner: str = Depends(owner_key)):
        key = "" if data.clear_api_key else (data.api_key or "").strip() or None
        config = storage.save_api_settings(
            owner, data.provider, data.base_url, data.model, key, data.disable_thinking
        )
        return _public_settings(config, "saved")

    @app.post("/api/settings/test")
    async def test_connection(data: ConnectionTarget, owner: str = Depends(owner_key)):
        start = monotonic()
        key = (data.api_key or "").strip()
        if data.profile_id:
            profile = await asyncio.to_thread(storage.get_profile, owner, data.profile_id)
            if profile is None:
                return _profile_not_found()
            if not key and profile.base_url == data.base_url:
                key = profile.api_key
        elif not key and data.use_saved_key:
            config, source = await asyncio.to_thread(_effective_settings, storage, owner)
            if source != "env" or config.base_url == data.base_url:
                key = config.api_key
        if not key:
            return {
                "ok": False,
                "message": "An API key is required.",
                "latency_ms": 0,
                "error_code": "API_KEY_REQUIRED",
            }

        code = "CONNECTION_FAILED"
        status = None
        try:
            async with asyncio.timeout(12), httpx.AsyncClient(timeout=12) as client:
                endpoint = f"{data.base_url}/chat/completions"
                headers = {"Authorization": f"Bearer {key}"}
                payload = {
                    "model": data.model,
                    "messages": [{"role": "user", "content": "Reply OK."}],
                    "max_tokens": 5,
                }
                thinking = data.disable_thinking and supports_thinking_control(
                    data.base_url, data.model
                )
                if thinking:
                    # Kimi can reject very small output limits even for a simple probe.
                    payload.update(DISABLED_THINKING, max_tokens=32)
                upstream = await client.post(endpoint, headers=headers, json=payload)
                if thinking and upstream.status_code == 400:
                    payload.pop("thinking")
                    upstream = await client.post(endpoint, headers=headers, json=payload)
                status = upstream.status_code
                if upstream.is_success:
                    result = upstream.json()
                    if isinstance(result, dict) and result.get("choices"):
                        code = "CONNECTION_OK"
                else:
                    code = "PROVIDER_REJECTED"
        except (TimeoutError, httpx.TimeoutException):
            code = "CONNECTION_TIMEOUT"
        except (httpx.HTTPError, ValueError):
            pass
        messages = {
            "CONNECTION_OK": "Connection successful.",
            "CONNECTION_FAILED": "Could not reach a compatible chat completion endpoint.",
            "CONNECTION_TIMEOUT": "The provider did not respond within 12 seconds.",
            "PROVIDER_REJECTED": f"The provider returned HTTP {status}.",
        }
        return {
            "ok": code == "CONNECTION_OK",
            "message": messages[code],
            "latency_ms": round((monotonic() - start) * 1000),
            "error_code": code,
            "provider_status": status,
        }

    @app.get("/api/settings/profiles")
    def profiles(owner: str = Depends(owner_key)):
        return [_public_profile(profile) for profile in storage.list_profiles(owner)]

    @app.post("/api/settings/profiles")
    def save_profile(data: ProfileSettings, owner: str = Depends(owner_key)):
        key = "" if data.clear_api_key else (data.api_key or "").strip() or None
        config = APIConfig(data.provider, data.base_url, data.model, "", data.disable_thinking)
        profile = storage.save_profile(
            owner, data.name, config, key, profile_id=data.profile_id, activate=data.activate
        )
        return _public_profile(profile) if profile else _profile_not_found()

    @app.post("/api/settings/profiles/{profile_id}/activate")
    def activate_profile(profile_id: str, owner: str = Depends(owner_key)):
        profile = storage.activate_profile(owner, profile_id)
        return _public_profile(profile) if profile else _profile_not_found()

    @app.get("/api/settings/profiles/{profile_id}")
    def get_profile(profile_id: str, owner: str = Depends(owner_key)):
        profile = storage.get_profile(owner, profile_id)
        return _public_profile(profile) if profile else _profile_not_found()

    @app.delete("/api/settings/profiles/{profile_id}", status_code=204)
    def delete_profile(profile_id: str, owner: str = Depends(owner_key)):
        if not storage.delete_profile(owner, profile_id):
            return _profile_not_found()
        return Response(status_code=204)

    @app.get("/api/presets")
    def presets():
        return _TOPICS

    @app.get("/api/showcases")
    def showcases():
        return [
            {
                **{key: run[key] for key in ("showcase_id", "topic", "language", "domain_tag")},
                "node_count": len(run["het"]["tree"]["nodes"]),
                "citation_count": len(run["het"]["citations"]),
                "paper_count": len(run["retrieved_papers"]),
                "has_ablation": run["flat"] is not None,
            }
            for run in _showcases().values()
        ]

    @app.get("/api/showcases/{showcase_id}")
    def showcase(showcase_id: str):
        return _showcases().get(showcase_id) or _error(404, "RUN_NOT_FOUND", "Showcase not found.")

    @app.post("/api/showcases/{showcase_id}/history")
    def record_showcase(showcase_id: str, owner: str = Depends(owner_key)):
        run = _showcases().get(showcase_id)
        if run is None:
            return _error(404, "RUN_NOT_FOUND", "Showcase not found.")
        run_id = f"showcase:{owner}:{showcase_id}"
        storage.save_run(
            owner,
            {
                **run,
                "run_id": run_id,
                "mode": "showcase",
                "finished_at": run["created_at"],
                "created_at": timestamp(),
            },
        )
        return {"run_id": run_id}

    @app.get("/api/corpus")
    def corpus():
        index_dir = _local_index_dir()
        _ensure_local_index(index_dir)
        return {
            "local_corpus": _index_counts(index_dir),
            "online_sources": [
                {"id": "arxiv", "name": "arXiv API", "enabled": True},
                {"id": "semantic_scholar", "name": "Semantic Scholar Graph API", "enabled": True},
            ],
        }

    @app.post("/api/research")
    async def research(data: ResearchRequest, request: Request, owner: str = Depends(owner_key)):
        nonlocal active_total
        config = None
        if not data.mock:
            if data.profile_id:
                config = await asyncio.to_thread(storage.get_profile, owner, data.profile_id)
                if config is None:
                    return _profile_not_found()
            else:
                config, _ = await asyncio.to_thread(_effective_settings, storage, owner)
            if not config.api_key:
                return _error(400, "API_KEY_REQUIRED", "Configure an API key to run live research.")

        streaming = _STREAM in request.headers.get("accept", "")
        raw_key = (request.headers.get("idempotency-key") or "").strip()[:128]
        idem_key = (owner, raw_key) if raw_key else None
        async with guard_lock:
            now = monotonic()
            for key, entry in list(idempotency.items()):
                if entry["status"] == "completed" and now - entry["completed_at"] > 600.0:
                    del idempotency[key]

            if idem_key and (entry := idempotency.get(idem_key)):
                if entry["status"] == "in_flight":
                    return _error(
                        409, "DUPLICATE_REQUEST", "This research request is already running."
                    )
                cached = entry["payload"]
                if streaming:
                    line = json.dumps({"result": cached}, ensure_ascii=False) + "\n"
                    return StreamingResponse(iter([line]), media_type=_STREAM)
                return cached

            # Even with unusually high quotas, never evict an in-flight key.
            cache_full = idem_key and len(idempotency) >= 256
            oldest = None
            if cache_full:
                oldest = min(
                    (key for key, item in idempotency.items() if item["status"] == "completed"),
                    key=lambda key: idempotency[key]["completed_at"],
                    default=None,
                )
            if (
                active_by_owner.get(owner, 0) >= max_per_owner
                or active_total >= max_total
                or (cache_full and oldest is None)
            ):
                return _error(
                    429,
                    "CONCURRENCY_LIMIT",
                    "Too many research tasks are running right now. Please try again shortly.",
                )

            if idem_key:
                if oldest is not None:
                    del idempotency[oldest]
                idempotency[idem_key] = {"status": "in_flight", "started_at": now}
            active_total += 1
            active_by_owner[owner] = active_by_owner.get(owner, 0) + 1

        released = False
        saved: dict[str, Any] | None = None

        async def release() -> None:
            nonlocal active_total, released
            async with guard_lock:
                if released:
                    return
                released = True
                active_total -= 1
                active_by_owner[owner] -= 1
                if not active_by_owner[owner]:
                    del active_by_owner[owner]
                if idem_key:
                    if saved is not None:
                        idempotency[idem_key] = {
                            "status": "completed", "completed_at": monotonic(), "payload": saved
                        }
                    elif idempotency.get(idem_key, {}).get("status") == "in_flight":
                        del idempotency[idem_key]

        async def execute(
            on_stage: Callable[[str], None] | None = None,
            on_event: EventCallback | None = None,
            on_survey: EventCallback | None = None,
        ):
            nonlocal saved
            payload = await _run_research(data, config, on_stage, on_event, on_survey)
            await asyncio.to_thread(storage.save_run, owner, payload)
            saved = payload
            return payload

        message = "Research could not complete. Check the provider and try again."
        if not streaming:
            try:
                return await execute()
            except Exception as error:
                _LOG.error("Research failed (%s): %s", type(error).__name__, str(error)[:300])
                return _error(502, "RESEARCH_FAILED", message)
            finally:
                await release()

        async def events() -> AsyncGenerator[str, None]:
            queue: asyncio.Queue[dict[str, Any] | None] = asyncio.Queue()

            async def run() -> None:
                try:
                    payload = await execute(
                        lambda stage: queue.put_nowait({"stage": stage}),
                        queue.put_nowait,
                        lambda survey: queue.put_nowait({"survey": survey}),
                    )
                    queue.put_nowait({"result": payload})
                except Exception as error:
                    _LOG.error("Research failed (%s): %s", type(error).__name__, str(error)[:300])
                    queue.put_nowait({"error_code": "RESEARCH_FAILED", "message": message})
                finally:
                    queue.put_nowait(None)

            task = asyncio.create_task(run())
            try:
                while (event := await queue.get()) is not None:
                    yield json.dumps(event, ensure_ascii=False) + "\n"
            finally:
                task.cancel()
                try:
                    with suppress(asyncio.CancelledError):
                        await task
                finally:
                    await release()

        return _ResearchStream(events(), release)

    @app.get("/api/runs")
    def runs(owner: str = Depends(owner_key)):
        return storage.runs(owner)

    @app.get("/api/runs/{run_id}")
    def get_run(run_id: str, owner: str = Depends(owner_key)):
        run = storage.run(owner, run_id)
        if run is None:
            return _error(404, "RUN_NOT_FOUND", "Research run not found.")
        return run

    @app.delete("/api/runs/{run_id}", status_code=204)
    def delete_run(run_id: str, owner: str = Depends(owner_key)):
        if not storage.delete_run(owner, run_id):
            return _error(404, "RUN_NOT_FOUND", "Research run not found.")
        return Response(status_code=204)

    return app


app = create_app()
