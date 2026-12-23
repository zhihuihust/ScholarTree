"""Bilingual offline reports and the local web application's public API."""

import asyncio
import json
import re
import shutil
import sqlite3
import subprocess
from http.cookies import SimpleCookie
from pathlib import Path

import httpx
import pytest
from fastapi.testclient import TestClient

from scholartree.agent import graph
from scholartree.agent._mock_zh import ChineseScriptedMockLLMClient
from scholartree.agent.llm_client import ScriptedMockLLMClient
from scholartree.agent.traceable_writer import SurveyReport, verify_citations
from scholartree.models.het import HETTree
from scholartree.rag.chunker import chunk_paper, load_sample_papers
from scholartree.web import server

_PASSWORD = "a-local-passphrase"
_PROVIDER = {
    "provider": "custom",
    "base_url": "https://provider.example/v1/",
    "model": "example-model",
}
_KEY = "test-provider-secret-end1"


@pytest.fixture
def web(tmp_path, monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "")
    monkeypatch.delenv("OPENAI_BASE_URL", raising=False)
    monkeypatch.delenv("LLM_MODEL", raising=False)
    monkeypatch.delenv("INDEX_DIR", raising=False)
    monkeypatch.delenv("SCHOLARTREE_ICP_BEIAN", raising=False)
    monkeypatch.delenv("SCHOLARTREE_MPS_BEIAN", raising=False)
    monkeypatch.delenv("SCHOLARTREE_MPS_BEIAN_CODE", raising=False)
    monkeypatch.setattr(server, "_DATA", tmp_path / "data")
    path = tmp_path / "web.sqlite"
    return server.create_app(path), path


def _register(client, username="reader"):
    return client.post(
        "/api/auth/register",
        json={"username": username, "password": _PASSWORD, "display_name": "研究者"},
    )


def test_root_assets_and_bilingual_presets(web):
    app, _ = web
    with TestClient(app) as client:
        home = client.get("/")
        assert home.status_code == 200
        assert '<html lang="zh" class="i18n-pending">' in home.text
        assert home.headers["Cache-Control"] == "no-store, max-age=0"
        assert "research-form" in home.text and "ScholarTree" in home.text
        assert 'id="depth-picker-btn"' not in home.text
        for name in ("favicon.svg", "styles.css", "app.js"):
            assert f'/static/{name}?v=20261224a"' in home.text
        breadcrumb = home.text.split('<div class="workspace-breadcrumb">', 1)[1].split(
            "</div>", 1
        )[0]
        for control in ("skip-replay", "replay-showcase"):
            assert f'id="{control}"' in breadcrumb
        topbar = home.text.split('<header class="topbar">', 1)[1].split("</header>", 1)[0]
        assert 'id="mobile-sidebar-toggle"' in topbar
        sidebar = home.text.split('<aside id="sidebar"', 1)[1].split("</aside>", 1)[0]
        header = sidebar.split('<div class="sidebar-header">', 1)[1].split("</div>", 1)[0]
        assert 'id="brand"' in header and 'id="sidebar-toggle"' in header
        composer = home.text.split('<form id="research-form"', 1)[1].split("</form>", 1)[0]
        assert "<select" not in composer
        assert 'id="model-picker-btn"' in composer
        assert 'popovertarget="model-picker-menu"' in composer
        assert 'id="model-picker-menu"' in composer
        footer = home.text.split('<footer class="sidebar-footer">', 1)[1].split("</footer>", 1)[0]
        controls = ("language-switch", "rail-language", "open-settings", "sign-in", "account")
        assert all(f'id="{control}"' in footer for control in controls)
        assert "data-mode=" not in home.text
        assert 'name="compare" type="checkbox">' in home.text
        assert (
            "script" in home.text
            and "default-src 'self'" in home.headers["Content-Security-Policy"]
        )
        assert not re.search(r'\b(?:src|href)="(?:https?:)?//', home.text)
        for name in ("styles.css", "app.js", "i18n.js", "tree_viz.js", "favicon.svg"):
            assert client.get(f"/static/{name}").status_code == 200
        versioned_styles = client.get("/static/styles.css?v=20261224a")
        assert versioned_styles.headers["Cache-Control"] == "public, max-age=31536000, immutable"
        assert client.get("/static/styles.css").headers["Cache-Control"] == "no-store, max-age=0"
        assert client.get("/static/app.js").text.count("?v=20261224a") == 2
        presets_response = client.get("/api/presets")
        assert presets_response.headers["Cache-Control"] == "no-store, max-age=0"
        presets = presets_response.json()
        assert set(presets) == {"zh", "en"}
        assert all(len(set(topics)) == 4 for topics in presets.values())
        assert all(re.search("[\u3400-\u9fff]", topic) for topic in presets["zh"])
        assert list(client.get("/api/settings/providers").json()) == [
            "deepseek",
            "openai",
            "anthropic",
            "google",
            "qwen",
            "zhipu",
            "moonshot",
            "minimax",
            "doubao",
            "siliconflow",
            "openrouter",
            "custom",
        ]


def test_gfm_table_dividers_render_clickable_citations(web, tmp_path):
    jsc = Path("/System/Library/Frameworks/JavaScriptCore.framework/Versions/A/Helpers/jsc")
    engine = shutil.which("node") or (jsc if jsc.is_file() else None)
    if engine is None:
        pytest.skip("Node.js or JavaScriptCore is needed to run the Markdown renderer.")
    app, _ = web
    with TestClient(app) as client:
        source = client.get("/static/app.js").text
    start = source.index("function citationButton(")
    end = source.index("function mappedMetric(")
    test = tmp_path / "markdown-tables.js"
    test.write_text(
        """
const state = {};
const label = (key) => key;
function el(tag, className, textContent) {
  return {
    tag, className, textContent, dataset: {}, children: [], attrs: {},
    append(...children) { this.children.push(...children); },
    setAttribute(key, value) { this.attrs[key] = value; },
    add(tag) { const child = el(tag); this.append(child); return child; },
    createTHead() { return this.add("thead"); },
    createTBody() { return this.add("tbody"); },
    insertRow() { return this.add("tr"); },
    insertCell() { return this.add("td"); },
  };
}
"""
        + source[start:end]
        + """
for (const divider of ["|:--|:--|:--|:--|", "|---|---|", "| :---: | ---: |", "|-|-|"]) {
  const columns = divider.split("|").length - 2;
  const header = "|" + Array(columns).fill("Header").join("|") + "|";
  const row = "|[1][2]|" + " value |".repeat(columns - 1);
  const output = renderMarkdown([header, divider, row].join("\\n"), {1: {}, 2: {}});
  const table = output.children[0].children[0];
  if (table.tag !== "table" || table.children[0].children[0].children.length !== columns) {
    throw new Error("Incorrect table for " + divider);
  }
  const buttons = table.children[1].children[0].children[0].children.filter(
    (item) => item.tag === "button" && item.className === "citation-pill" && item.type === "button"
  );
  if (buttons.map((button) => button.dataset.citation).join() !== "1,2") {
    throw new Error("Missing citation buttons for " + divider);
  }
}
""",
        encoding="utf-8",
    )
    result = subprocess.run([engine, str(test)], capture_output=True, text=True, timeout=10)
    assert result.returncode == 0, result.stderr


def test_account_cookie_scrypt_and_session_revocation(web):
    app, path = web
    with TestClient(app) as client:
        assert client.get("/api/auth/me").json() == {"authenticated": False, "user": None}
        response = _register(client, " Reader ")
        assert response.status_code == 201
        user = response.json()
        assert user == {"id": 1, "username": "reader", "display_name": "研究者"}
        cookie = response.headers["Set-Cookie"]
        assert "HttpOnly" in cookie and "SameSite=lax" in cookie
        assert client.get("/api/auth/me").json() == {"authenticated": True, "user": user}
        token = client.cookies["scholartree_session"]
        assert _register(client, "reader").status_code == 409
        assert _register(client, "second").status_code == 201
    with sqlite3.connect(path) as db:
        hashes = [row[0] for row in db.execute("SELECT password_hash FROM users ORDER BY id")]
        assert len(set(hashes)) == 2
        assert all(re.fullmatch(r"[0-9a-f]{32}:[0-9a-f]{64}", hashed) for hashed in hashes)
        assert all(_PASSWORD not in hashed for hashed in hashes)
        assert db.execute("SELECT token FROM sessions WHERE token = ?", (token,)).fetchone() is None

    with TestClient(server.create_app(path)) as client:
        login = "/api/auth/login"
        assert client.post(login, json={"username": "reader", "password": "bad"}).status_code == 401
        assert client.post(login, json={"username": "READER", "password": _PASSWORD}).json() == user
        token = client.cookies["scholartree_session"]
        assert client.post("/api/auth/logout").json() == {"authenticated": False}
        assert "scholartree_session" not in client.cookies
        client.cookies.set("scholartree_session", token)
        assert not client.get("/api/auth/me").json()["authenticated"]


def test_saved_settings_mask_preserve_clear_and_isolate(web, monkeypatch):
    app, path = web
    monkeypatch.setenv("OPENAI_API_KEY", "environment-credential")
    monkeypatch.setenv("OPENAI_BASE_URL", "https://api.openai.com/v1")
    monkeypatch.setenv("LLM_MODEL", "environment-model")
    with TestClient(app) as guest, TestClient(app) as owner:
        assert _register(owner).is_success
        default = owner.get("/api/settings")
        assert default.json() == {
            "provider": "openai",
            "base_url": "https://api.openai.com/v1",
            "model": "environment-model",
            "disable_thinking": True,
            "has_api_key": True,
            "api_key_masked": "••••tial",
            "source": "env",
        }
        assert "environment-credential" not in default.text
        config = {**_PROVIDER, "api_key": _KEY}
        saved = owner.post("/api/settings", json=config)
        assert saved.is_success
        assert _KEY not in saved.text
        assert saved.json()["api_key_masked"] == "••••end1"
        assert guest.get("/api/settings").json()["source"] == "env"
        guest_token = guest.cookies[server._GUEST_COOKIE]
        assert server._valid_guest_token(guest_token)
        assert server._GUEST_COOKIE not in owner.cookies
        assert guest.post("/api/settings", json={**_PROVIDER, "model": "guest-model"}).is_success
        updated = owner.post("/api/settings", json={**_PROVIDER, "model": "updated", "api_key": ""})
        assert updated.json()["has_api_key"]
        assert updated.json()["base_url"] == _PROVIDER["base_url"].rstrip("/")
        assert guest.get("/api/settings").json()["model"] == "guest-model"
        bad = owner.post("/api/settings", json={**config, "base_url": "http://::invalid"})
        assert bad.status_code == 422 and _KEY not in bad.text
        blocked = owner.post("/api/settings", json=config, headers={"Origin": "https://other.test"})
        assert blocked.status_code == 403
        response = owner.post("/api/settings", json={**_PROVIDER, "clear_api_key": True})
        assert response.json()["source"] == "saved"
        assert not response.json()["has_api_key"]
        assert owner.post("/api/auth/logout").is_success
        anonymous_settings = owner.get("/api/settings").json()
        assert anonymous_settings["source"] == "env"
        assert anonymous_settings["model"] == "environment-model"
    restarted = server.create_app(path)
    with (
        TestClient(restarted, cookies={server._GUEST_COOKIE: guest_token}) as returning_guest,
        TestClient(restarted) as other_guest,
    ):
        assert returning_guest.get("/api/settings").json()["model"] == "guest-model"
        anonymous_settings = other_guest.get("/api/settings").json()
        assert anonymous_settings["source"] == "env"
        assert anonymous_settings["model"] == "environment-model"


def test_connection_sends_minimal_request_and_handles_provider_errors(web, monkeypatch):
    app, _ = web
    calls = []
    response_status = 200
    original_client = httpx.AsyncClient

    def upstream(request):
        calls.append(
            (str(request.url), request.headers["Authorization"], json.loads(request.content))
        )
        if response_status is None:
            raise httpx.ReadTimeout("timeout", request=request)
        return httpx.Response(response_status, json={"choices": [{"message": {"content": "OK"}}]})

    def mock_http_client(**kwargs):
        assert kwargs["timeout"] == 12
        return original_client(transport=httpx.MockTransport(upstream), **kwargs)

    monkeypatch.setattr(server.httpx, "AsyncClient", mock_http_client)
    with TestClient(app) as client:
        test_url = "/api/settings/test"
        assert client.post(test_url, json=_PROVIDER).json()["error_code"] == "API_KEY_REQUIRED"
        assert not calls
        client.post("/api/settings", json={**_PROVIDER, "api_key": _KEY})
        result = client.post(test_url, json=_PROVIDER)
        assert result.json()["ok"] is True and result.json()["latency_ms"] >= 0
        url, authorization, body = calls[-1]
        assert url == _PROVIDER["base_url"] + "chat/completions"
        assert authorization == f"Bearer {_KEY}"
        assert body["max_tokens"] == 5 and body["model"] == _PROVIDER["model"]
        assert len(body["messages"]) == 1
        response_status = 401
        rejected = client.post(test_url, json={**_PROVIDER, "api_key": "supplied"})
        assert calls[-1][1] == "Bearer supplied"
        assert rejected.json()["ok"] is False and rejected.json()["provider_status"] == 401
        assert "supplied" not in rejected.text and _KEY not in result.text
        response_status = None
        assert client.post(test_url, json=_PROVIDER).json()["error_code"] == "CONNECTION_TIMEOUT"


def test_moonshot_settings_migrate_and_connection_retries_without_thinking(web, monkeypatch):
    _, path = web
    guest_token = "legacy_guest_token_0123456789abcdef"
    with sqlite3.connect(path) as db:
        db.execute("ALTER TABLE api_settings DROP COLUMN disable_thinking")
        db.execute(
            "INSERT INTO api_settings VALUES (?, ?, ?, ?, ?, ?)",
            (
                server._guest_owner_key(guest_token),
                "moonshot",
                _KEY,
                "https://api.moonshot.cn/v1",
                "kimi-k2.6",
                "legacy",
            ),
        )

    calls = []
    original_client = httpx.AsyncClient

    def upstream(request):
        body = json.loads(request.content)
        calls.append(body)
        if "thinking" in body:
            return httpx.Response(400, json={"error": "unknown parameter: thinking"})
        return httpx.Response(200, json={"choices": [{"message": {"content": "OK"}}]})

    monkeypatch.setattr(
        server.httpx,
        "AsyncClient",
        lambda **kwargs: original_client(transport=httpx.MockTransport(upstream), **kwargs),
    )
    with TestClient(server.create_app(path)) as client:
        client.cookies.set(server._GUEST_COOKIE, guest_token)
        presets = client.get("/api/settings/providers").json()
        assert presets["moonshot"] == {
            "base_url": "https://api.moonshot.cn/v1",
            "model": "kimi-k2.5",
        }
        settings = client.get("/api/settings").json()
        assert settings["disable_thinking"] is True and settings["has_api_key"]
        (profile,) = client.get("/api/settings/profiles").json()
        assert profile["name"] == profile["model"] == "kimi-k2.6" and profile["is_active"]
        assert profile["api_key_masked"] == settings["api_key_masked"]
        target = {"provider": "moonshot", **presets["moonshot"]}
        assert client.post("/api/settings/test", json=target).json()["ok"] is True
        assert calls[0]["thinking"] == {"type": "disabled"} and "thinking" not in calls[1]
        target["disable_thinking"] = False
        assert client.post("/api/settings", json=target).json()["disable_thinking"] is False
        assert client.get("/api/settings").json()["disable_thinking"] is False
        assert client.post("/api/settings/test", json=target).json()["ok"] is True
        assert len(calls) == 3 and "thinking" not in calls[-1]


@pytest.mark.parametrize("snapshot_contents", [None, b"", b"[]"])
def test_corpus_reports_indexed_papers_and_chunks_with_online_sources(
    web, tmp_path, monkeypatch, snapshot_contents
):
    app, _ = web
    monkeypatch.chdir(tmp_path)
    snapshot = server._DATA / "index" / "bm25_corpus.json"
    if snapshot_contents is not None:
        snapshot.parent.mkdir(parents=True)
        snapshot.write_bytes(snapshot_contents)

    with TestClient(app) as client:
        papers = load_sample_papers("en")
        online_sources = [
            {"id": "arxiv", "name": "arXiv API", "enabled": True},
            {"id": "semantic_scholar", "name": "Semantic Scholar Graph API", "enabled": True},
        ]
        assert client.get("/api/corpus").json() == {
            "local_corpus": {
                "papers": len(papers),
                "chunks": sum(len(chunk_paper(paper)) for paper in papers),
            },
            "online_sources": online_sources,
        }
        assert snapshot.stat().st_size > 2

        override = tmp_path / "custom-index"
        override.mkdir()
        custom_snapshot = override / "bm25_corpus.json"
        records = [{"paper_id": f"qasper-{i}"} for i in range(300)]
        contents = json.dumps(records + records[:2]).encode()
        custom_snapshot.write_bytes(contents)
        monkeypatch.setenv("INDEX_DIR", override.name)

        assert client.get("/api/corpus").json() == {
            "local_corpus": {"papers": 300, "chunks": 302},
            "online_sources": online_sources,
        }
        assert custom_snapshot.read_bytes() == contents


@pytest.mark.parametrize(
    ("language", "summary", "comparison", "references", "punctuation"),
    [
        ("en", "Abstract", "3. Experimental Benchmarks and Synthesis", "References", "."),
        ("zh", "摘要", "3. 实验基准与综合对比", "参考文献", "。"),
    ],
)
def test_bilingual_surveys_use_citable_prose_and_reconcile_benchmarks(
    web, language, summary, comparison, references, punctuation
):
    app, _ = web
    chunks = {
        chunk.chunk_id: chunk.content
        for paper in load_sample_papers(language)
        for chunk in chunk_paper(paper)
    }
    with TestClient(app) as client:
        for i, topic in enumerate(client.get("/api/presets").json()[language]):
            result = client.post(
                "/api/research", json={"topic": topic, "language": language, "mock": True}
            )
            assert result.status_code == 200
            payload = result.json()
            assert payload["language"] == language and payload["mode"] == "demo"
            assert payload["token_accounting"] == "mock_character_estimate"
            assert payload["token_reduction_pct"] > 0
            het, flat = payload["het"], payload["flat"]
            assert het["metrics"]["total_tokens"] < flat["metrics"]["total_tokens"]
            for report in (het, flat):
                assert report["metrics"]["valid_citation_rate"] == 1.0
                assert report["metrics"]["citation_coverage"] >= 0.85
                assert report["metrics"]["total_tool_calls"] == 7
                body = report["markdown"].split(f"## {references}", 1)[0]
                assert body != report["markdown"]
                paragraphs = body.split(f"## {summary}\n\n")[1].split("\n## ", 1)[0].strip()
                assert len(paragraphs.split("\n\n")) == 1
                for paragraph in paragraphs.split("\n\n"):
                    assert paragraph.count(punctuation) >= 2
                assert not re.search(r"^[-*] ", body, re.M)
                headings = re.findall(r"^## (.+)$", report["markdown"], re.M)
                assert headings[0] == summary and headings[-1] == references
                assert headings[1:5] == (
                    [
                        "1. 引言与研究背景",
                        "2. 核心研究方向与方法剖析",
                        comparison,
                        "4. 局限性与未来研究方向",
                    ]
                    if language == "zh"
                    else [
                        "1. Introduction and Background",
                        "2. Core Research Directions and Methodologies",
                        comparison,
                        "4. Limitations and Future Directions",
                    ]
                )
                assert "| ---" in body
            tree = het["tree"]["nodes"]
            assert tree["N0"]["children_ids"] == ["N0.1", "N0.2"]
            assert tree["N0.2"]["prev_sibling_id"] == "N0.1"
            assert len(het["citations"]) == len({cite["paper_id"] for cite in het["citations"]})
            assert any(len(cite["supporting_chunks"]) > 1 for cite in het["citations"])
            for cite in het["citations"]:
                assert cite["source_quote"] in chunks[cite["source_chunk_id"]]
                assert cite["node_path"] == ["N0", cite["node_id"]]
                assert het["traceability_links"][str(cite["index"])] == cite
                for support in cite["supporting_chunks"]:
                    assert support["source_quote"] in chunks[support["source_chunk_id"]]
            if i == 0:
                lite = next(
                    t
                    for t in het["reconciled_tables"]["tables"]
                    if t["benchmark"] == "swe-bench lite"
                )
                configurations = [row["method"] for row in lite["rows"]]
                assert any("CodeActAgent v1.8 (GPT-4o)" == name for name in configurations)
                assert any(
                    "CodeActAgent v1.8 (Claude 3.5 Sonnet)" == name for name in configurations
                )


def test_history_read_and_delete_require_ownership_and_survive_restart(web):
    app, path = web
    with TestClient(app) as first, TestClient(app) as second:
        assert _register(first).is_success
        assert _register(second, "another-user").is_success
        response = first.post(
            "/api/research", json={"topic": "SWE-bench", "compare": False, "mock": True}
        )
        payload = response.json()
        assert response.status_code == 200
        assert payload["flat"] is None and payload["token_reduction_pct"] is None
        route = f"/api/runs/{payload['run_id']}"
        assert first.get(route).json() == payload
        assert first.get("/api/runs").json() == [
            {
                "run_id": payload["run_id"],
                "topic": payload["topic"],
                "language": "en",
                "mode": "demo",
                "created_at": payload["created_at"],
                "het_tokens": payload["het"]["metrics"]["total_tokens"],
                "flat_tokens": None,
                "node_count": len(payload["het"]["tree"]["nodes"]),
                "citation_count": len(payload["het"]["citations"]),
                "token_reduction_pct": None,
            }
        ]
        assert second.get("/api/runs").json() == []
        assert second.get(route).status_code == second.delete(route).status_code == 404
        first.post("/api/auth/logout")
        assert first.get(route).status_code == 404
    with TestClient(server.create_app(path)) as first:
        first.post("/api/auth/login", json={"username": "reader", "password": _PASSWORD})
        assert first.get(route).json() == payload
        assert first.delete(route).status_code == 204
        assert first.get("/api/runs").json() == []


def _research_payload(data):
    return {
        "run_id": server.uuid4().hex,
        "created_at": server.timestamp(),
        "topic": data.topic,
        "language": data.language,
        "mode": "demo",
        "flat": None,
    }


@pytest.mark.parametrize("stream_first", [False, True])
def test_research_replays_saved_payload_in_both_formats(web, monkeypatch, stream_first):
    app, _ = web
    now = 0.0
    calls = []

    async def run(data, config, on_stage, *_):
        calls.append(data.topic)
        if on_stage:
            on_stage("root")
        return _research_payload(data)

    monkeypatch.setattr(server, "_run_research", run)
    monkeypatch.setattr(server, "monotonic", lambda: now)
    headers = {"Idempotency-Key": "one"}
    stream = {**headers, "Accept": server._STREAM}
    body = {"topic": "文献", "mock": True}
    with TestClient(app) as client:
        def post(headers):
            return client.post("/api/research", json=body, headers=headers)

        first = post(stream if stream_first else headers)
        saved = json.loads(first.text.splitlines()[-1])["result"] if stream_first else first.json()
        assert post(headers).json() == saved
        replay = post(stream)
        assert replay.headers["content-type"].startswith(server._STREAM)
        assert [json.loads(line) for line in replay.iter_lines()] == [{"result": saved}]
        assert calls == ["文献"]
        now += 601
        assert post(headers).json()["run_id"] != saved["run_id"]
        assert calls == ["文献", "文献"]


@pytest.mark.asyncio
async def test_research_duplicate_and_independent_owner_and_global_limits(tmp_path, monkeypatch):
    monkeypatch.setenv("SCHOLARTREE_MAX_CONCURRENT_PER_OWNER", "2")
    monkeypatch.setenv("SCHOLARTREE_MAX_CONCURRENT_TOTAL", "3")
    app = server.create_app(tmp_path / "limits.sqlite")
    started = asyncio.Queue()
    finish = asyncio.Event()

    async def run(data, *_):
        started.put_nowait(data.topic)
        await finish.wait()
        return _research_payload(data)

    monkeypatch.setattr(server, "_run_research", run)
    transport = httpx.ASGITransport(app=app)
    async with (
        httpx.AsyncClient(transport=transport, base_url="http://testserver") as alice,
        httpx.AsyncClient(transport=transport, base_url="http://testserver") as bob,
        asyncio.timeout(10),
    ):
        await alice.get("/")
        await bob.get("/")

        async def post(client, topic, key=None, stream=False):
            headers = {"Idempotency-Key": key} if key else {}
            if stream:
                headers["Accept"] = server._STREAM
            return await client.post(
                "/api/research", json={"topic": topic, "mock": True}, headers=headers
            )

        tasks = []
        try:
            for client, topic, key, stream in (
                (alice, "first", "a", True), (alice, "second", "b", False),
            ):
                tasks.append(asyncio.create_task(post(client, topic, key, stream)))
                assert await started.get() == topic
            duplicate = await post(alice, "first", "a")
            assert duplicate.status_code == 409
            assert duplicate.json()["error_code"] == "DUPLICATE_REQUEST"
            limited = await post(alice, "third", "c")
            assert limited.status_code == 429
            assert limited.json()["error_code"] == "CONCURRENCY_LIMIT"

            tasks.append(asyncio.create_task(post(bob, "other", "a")))
            assert await started.get() == "other"
            limited = await post(bob, "fourth", stream=True)
            assert limited.status_code == 429
            assert limited.json()["error_code"] == "CONCURRENCY_LIMIT"
        finally:
            finish.set()
            responses = await asyncio.gather(*tasks)
        assert all(response.is_success for response in responses)
        assert (await post(alice, "third", "c")).json()["topic"] == "third"
        assert (await post(bob, "fourth")).json()["topic"] == "fourth"


@pytest.mark.parametrize("stream", [False, True])
def test_failed_research_releases_slot_and_key(tmp_path, monkeypatch, stream):
    monkeypatch.setenv("SCHOLARTREE_MAX_CONCURRENT_TOTAL", "1")
    app = server.create_app(tmp_path / "retry.sqlite")
    calls = 0

    async def run(data, *_):
        nonlocal calls
        calls += 1
        if calls == 1:
            raise RuntimeError("unavailable")
        return _research_payload(data)

    monkeypatch.setattr(server, "_run_research", run)
    body = {"topic": "waves", "mock": True}
    headers = {"Idempotency-Key": "retry"}
    with TestClient(app) as client:
        client.get("/")
        first = client.post(
            "/api/research", json=body,
            headers={**headers, "Accept": server._STREAM} if stream else headers,
        )
        assert first.status_code == (200 if stream else 502)
        assert first.json()["error_code"] == "RESEARCH_FAILED"
        assert client.post("/api/research", json=body, headers=headers).json()["topic"] == "waves"
        assert calls == 2


@pytest.mark.asyncio
@pytest.mark.parametrize("stream", [False, True])
async def test_cancelled_research_releases_slot_and_key(tmp_path, monkeypatch, stream):
    monkeypatch.setenv("SCHOLARTREE_MAX_CONCURRENT_TOTAL", "1")
    app = server.create_app(tmp_path / "cancel.sqlite")
    started = asyncio.Event()

    async def run(data, *_):
        if not started.is_set():
            started.set()
            await asyncio.Event().wait()
        return _research_payload(data)

    monkeypatch.setattr(server, "_run_research", run)
    body = {"topic": "waves", "mock": True}
    headers = {"Idempotency-Key": "cancel"}
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as client:
        await client.get("/")
        async with asyncio.timeout(10):
            pending = asyncio.create_task(client.post(
                "/api/research", json=body,
                headers={**headers, "Accept": server._STREAM} if stream else headers,
            ))
            await started.wait()
            pending.cancel()
            with pytest.raises(asyncio.CancelledError):
                await pending
            retry = await client.post("/api/research", json=body, headers=headers)
            assert retry.json()["topic"] == "waves"


def test_research_stream_emits_real_stages_and_persists_result(web):
    app, _ = web
    with (
        TestClient(app) as client,
        client.stream(
            "POST",
            "/api/research",
            json={"topic": "SWE-bench", "mock": True},
            headers={"Accept": server._STREAM},
        ) as response,
    ):
        assert response.status_code == 200
        assert server._valid_guest_token(response.cookies.get(server._GUEST_COOKIE))
        events = [json.loads(line) for line in response.iter_lines()]
        assert [entry["stage"] for entry in events if "stage" in entry] == [
            "root",
            "retrieve",
            "reconcile",
            "write",
            "compare",
        ]
        result = events[-1]["result"]
        trace = [entry for entry in events if "type" in entry and entry["type"] != "writer_chunk"]
        types = [entry.get("type") for entry in events]
        writing = events[types.index("writer_started") + 1 : types.index("writer_finished")]
        assert len(writing) > 1 and len(writing) == types.count("writer_chunk")
        assert all(
            chunk["type"] == "writer_chunk" and chunk["node_id"] == "N0" for chunk in writing
        )
        draft = "".join(chunk["delta"] for chunk in writing)
        assert "## Abstract\n" in draft
        cited_order = dict.fromkeys(re.findall(r"\[([0-9]+)\]", draft))
        final_indices = {old: new for new, old in enumerate(cited_order, start=1)}
        checked = re.sub(r"\[([0-9]+)\]", lambda match: f"[{final_indices[match[1]]}]", draft)
        assert result["het"]["markdown"].startswith(checked.rstrip())
        assert {entry["type"] for entry in trace} >= {
            "node_created",
            "tool_started",
            "tool_finished",
            "node_split",
            "node_confirmed",
            "aggregate_started",
            "aggregate_finished",
            "writer_started",
            "writer_finished",
        }
        assert trace[0]["node_id"] == "N0"
        assert result["trace_events"] == trace
        for event in trace:
            assert {
                "ts",
                "step_id",
                "node_id",
                "duration_ms",
                "prompt_tokens",
                "completion_tokens",
            } <= event.keys()
        for start in (event for event in trace if event["type"] == "tool_started"):
            assert any(
                finish["step_id"] == start["step_id"] and finish["type"] == "tool_finished"
                for finish in trace
            )
        assert (
            sum(event["prompt_tokens"] for event in trace)
            == result["het"]["metrics"]["prompt_tokens"]
        )
        assert (
            sum(event["completion_tokens"] for event in trace)
            == result["het"]["metrics"]["completion_tokens"]
        )
        papers = result["retrieved_papers"]
        assert papers and len(papers) == len({paper["paper_id"] for paper in papers})
        assert any(paper["source"] == "local_rag" and paper["node_ids"] for paper in papers)
        assert next(entry["survey"] for entry in events if "survey" in entry) == result["het"]
        assert client.get(f"/api/runs/{result['run_id']}").json() == result


@pytest.mark.parametrize(
    ("requested_depth", "max_depth", "max_nodes", "max_steps"),
    [(None, 4, 24, 20), (2, 2, 12, 12), (3, 3, 24, 18)],
)
def test_research_depth_controls_tree_limits(
    web, monkeypatch, requested_depth, max_depth, max_nodes, max_steps
):
    app, _ = web
    runs, controllers = [], []
    run_graph = graph.run_scholartree
    controller = graph.HETController

    async def capture_run(topic, **options):
        runs.append(tuple(options[name] for name in ("max_depth", "max_nodes", "max_steps")))
        return await run_graph(topic, **options)

    def capture_controller(*args, **options):
        instance = controller(*args, **options)
        controllers.append((instance.max_depth, instance.max_nodes))
        return instance

    def split_to_limit(messages):
        instructions = messages[0]["content"]
        if instructions.startswith("HET controller"):
            allowed = instructions.split("Allowed now: ", 1)[1].split(".", 1)[0]
            if "SplitSubTopics" in allowed:
                return {
                    "action_type": "SplitSubTopics",
                    "reasoning": "Explore both subtopics.",
                    "sub_topics": ["First", "Second"],
                }
            return {"action_type": "Abort", "reasoning": "Finish.", "abort_reason": "No evidence."}
        return "## Abstract\n\nScope of the survey."

    monkeypatch.setattr(server, "run_scholartree", capture_run)
    monkeypatch.setattr(graph, "HETController", capture_controller)
    monkeypatch.setattr(
        server, "ScriptedMockLLMClient", lambda: ScriptedMockLLMClient(split_to_limit)
    )
    payload = {"topic": "Depth test", "compare": False, "mock": True}
    if requested_depth is not None:
        payload["max_depth"] = requested_depth
    with TestClient(app) as client:
        assert client.post("/api/research", json={**payload, "max_depth": 5}).status_code == 422
        response = client.post("/api/research", json=payload)
    assert response.status_code == 200
    nodes = response.json()["het"]["tree"]["nodes"]
    assert max(node["depth"] for node in nodes.values()) == max_depth
    assert len(nodes) == min(
        2 ** (max_depth + 1) - 1, max_nodes - 1 if max_nodes % 2 == 0 else max_nodes
    )
    assert runs == [(max_depth, max_nodes, max_steps)]
    assert controllers and set(controllers) == {(max_depth, max_nodes)}


def test_live_missing_key_and_bilingual_writer_dispatch(web, monkeypatch, tmp_path):
    app, _ = web
    messages = []
    options = []

    class ScriptedProvider(ChineseScriptedMockLLMClient):
        def __init__(self, **kwargs):
            super().__init__()
            options.append(kwargs)

        async def acomplete(self, turns, **kwargs):
            messages.append(turns.copy())
            return await super().acomplete(turns, **kwargs)

        async def aclose(self):
            options.append("closed")

    monkeypatch.setattr(server, "OpenAICompatibleClient", ScriptedProvider)
    index = tmp_path / "live-index"
    server._demo_retriever("zh", index)
    monkeypatch.setenv("INDEX_DIR", str(index))
    monkeypatch.setenv("EMBEDDING_BACKEND", "tfidf")
    monkeypatch.setenv("RERANKER_BACKEND", "lexical")
    payload = {"topic": "比较 SWE-bench Lite 上的编程智能体", "language": "zh", "mock": False}
    with TestClient(app) as client:
        missing = client.post("/api/research", json=payload, headers={"Accept": server._STREAM})
        assert missing.status_code == 400 and missing.json()["error_code"] == "API_KEY_REQUIRED"
        assert client.get("/api/runs").json() == []
        assert client.post("/api/settings", json={**_PROVIDER, "api_key": _KEY}).status_code == 200
        response = client.post("/api/research", json=payload)
        assert response.status_code == 200
        result = response.json()
        assert result["mode"] == "api"
        assert result["token_accounting"] == "provider_usage_with_estimate_if_missing"
        assert "## 参考文献" in result["het"]["markdown"] and result["flat"]
        (review,) = [e for e in result["trace_events"] if e["type"] == "report_verified"]
        assert review["source"] == "llm_critic" and review["action"] == "pass"
        assert review["prompt_tokens"] > 0
        writer = [
            turn["content"]
            for request in messages
            for turn in request
            if turn["content"].startswith("Traceable survey writer")
        ]
        assert len(writer) == 2
        assert all(
            "publication-style" in prompt
            and "## 摘要" in prompt
            and "#### 2.1.1" in prompt
            and "## 2. 核心研究方向与方法剖析" not in prompt
            and "answer the question directly" not in prompt
            for prompt in writer
        )
        assert options == [
            {
                "api_key": _KEY,
                "base_url": _PROVIDER["base_url"].rstrip("/"),
                "model": _PROVIDER["model"],
                "disable_thinking": True,
            },
            "closed",
        ]


def test_profiles_switch_isolate_and_keep_legacy_settings_in_sync(web, monkeypatch):
    app, path = web
    used = []

    async def capture(data, config, *_args):
        used.append(config)
        return {
            "run_id": "profile-run",
            "topic": data.topic,
            "language": data.language,
            "mode": "api",
            "created_at": server.timestamp(),
            "flat": None,
        }

    monkeypatch.setattr(server, "_run_research", capture)
    route = "/api/settings/profiles"
    with TestClient(app) as client, TestClient(app) as other:
        assert _register(other).is_success
        first = client.post(route, json={**_PROVIDER, "name": "First", "api_key": _KEY})
        second = client.post(
            route, json={**_PROVIDER, "name": "Second", "model": "other", "api_key": "key2"}
        )
        assert _KEY not in first.text and "key2" not in second.text
        assert first.json()["is_active"] and not second.json()["is_active"]
        first_id = first.json()["profile_id"]
        second_id = second.json()["profile_id"]
        assert client.get("/api/settings").json()["model"] == _PROVIDER["model"]
        assert other.post(f"{route}/{second_id}/activate").status_code == 404
        assert other.delete(f"{route}/{second_id}").status_code == 404
        assert (
            other.post(
                route, json={**_PROVIDER, "name": "Forbidden", "profile_id": second_id}
            ).status_code
            == 404
        )
        payload = {"topic": "Use selected model", "profile_id": second_id}
        assert other.post("/api/research", json=payload).status_code == 404
        assert client.post("/api/research", json=payload).json()["mode"] == "api"
        assert used[0].api_key == "key2" and used[0].model == "other"
        assert client.get("/api/settings").json()["model"] == _PROVIDER["model"]
        assert client.post(f"{route}/{second_id}/activate").json()["is_active"]
        assert client.get("/api/settings").json()["model"] == "other"
        renamed = client.post(route, json={**_PROVIDER, "name": "Renamed", "profile_id": second_id})
        assert renamed.json()["name"] == "Renamed" and renamed.json()["has_api_key"]
        client.post("/api/settings", json={**_PROVIDER, "model": "legacy-update"})
        assert client.get(route).json()[0]["model"] == "legacy-update"
        assert client.get(route).json()[0]["name"] == "Renamed"
        assert client.delete(f"{route}/{second_id}").status_code == 204
        assert client.get(route).json()[0]["profile_id"] == first_id
        assert client.get("/api/settings").json()["model"] == _PROVIDER["model"]
        assert client.delete(f"{route}/{first_id}").status_code == 204
    with TestClient(server.create_app(path)) as restarted:
        assert restarted.get(route).json() == []
        assert restarted.get("/api/settings").json()["source"] == "none"


def test_curated_showcases_are_citable_and_independent_of_history(web):
    app, _ = web
    with TestClient(app) as client:
        cards = client.get("/api/showcases").json()
        assert len(cards) == 3
        assert {card["showcase_id"]: card["language"] for card in cards} == {
            "post-training-alignment": "zh",
            "llm-agent-memory": "zh",
            "llm-agent-memory-en": "en",
        }
        assert {
            card["showcase_id"] for card in cards if card["has_ablation"]
        } == {"post-training-alignment", "llm-agent-memory-en"}
        for card in cards:
            run = client.get(f"/api/showcases/{card['showcase_id']}").json()
            assert run["mode"] == "showcase"
            report = SurveyReport.model_validate(run["het"])
            tree = HETTree.model_validate(report.tree)
            assert len(tree.nodes) == card["node_count"] >= 4
            assert len(report.citations) == card["citation_count"] >= 3
            assert len(run["retrieved_papers"]) == card["paper_count"]
            tool_calls = sum(event["type"] == "tool_finished" for event in run["trace_events"])
            assert report.metrics["total_tool_calls"] >= tool_calls > 0
            assert report.reconciled_tables["tables"]
            assert re.search(r"\|\s*:?---", report.markdown)
            _, metrics = verify_citations(report.markdown, report.citations)
            assert metrics["valid_citation_rate"] == 1.0
            assert metrics["citation_coverage"] >= 0.5
            sources = {hit["chunk_id"]: hit["content"] for hit in run["source_chunks"]}
            assert all(
                cite.source_quote in sources[cite.source_chunk_id] for cite in report.citations
            )
            if card["has_ablation"]:
                assert run["flat"] is not None
                het_tokens = report.metrics["total_tokens"]
                het_calls = report.metrics["total_tool_calls"]
                flat_metrics = run["flat"]["metrics"]
                flat_tokens = flat_metrics["total_tokens"]
                flat_calls = flat_metrics["total_tool_calls"]
                assert min(het_tokens, het_calls, flat_tokens, flat_calls) > 0
                assert het_tokens / het_calls < flat_tokens / flat_calls
                assert run["token_reduction_pct"] == pytest.approx(
                    100 * (flat_tokens - het_tokens) / flat_tokens
                )
                assert run.get("ablation_replay") is None
        assert client.get("/api/runs").json() == []
        assert client.get("/api/showcases/unknown").status_code == 404


def test_record_showcase_history_upserts_and_is_owner_scoped(web, monkeypatch):
    app, _ = web
    times = [f"2026-12-17T12:00:{second:02}.000+00:00" for second in range(5)]
    clock = iter(times)
    monkeypatch.setattr(server, "timestamp", lambda: next(clock))
    route = "/api/showcases/llm-agent-memory-en"
    other = "/api/showcases/post-training-alignment"
    with TestClient(app) as guest, TestClient(app) as member:
        assert _register(member).is_success
        missing = guest.post("/api/showcases/unknown/history")
        assert missing.status_code == 404
        assert missing.json()["error_code"] == "RUN_NOT_FOUND"

        curated = guest.get(route).json()
        assert guest.get("/api/runs").json() == []
        guest_open = guest.post(f"{route}/history")
        assert guest_open.is_success
        guest_id = guest_open.json()["run_id"]
        guest_run = f"/api/runs/{guest_id}"
        assert member.get("/api/runs").json() == []
        assert member.get(guest_run).status_code == member.delete(guest_run).status_code == 404

        member_open = member.post(f"{route}/history")
        assert member_open.is_success
        member_id = member_open.json()["run_id"]
        assert member_id != guest_id
        member_run = f"/api/runs/{member_id}"
        assert guest.get(member_run).status_code == guest.delete(member_run).status_code == 404

        for client, saved_id, created in (
            (guest, guest_id, times[0]),
            (member, member_id, times[1]),
        ):
            [item] = client.get("/api/runs").json()
            assert item["run_id"] == saved_id and item["mode"] == "showcase"
            assert item["created_at"] == created
            assert client.get(f"/api/runs/{saved_id}").json() == {
                **curated,
                "run_id": saved_id,
                "created_at": created,
                "finished_at": curated["created_at"],
            }

        other_id = guest.post(f"{other}/history").json()["run_id"]
        assert guest.get("/api/runs").json()[0]["run_id"] == other_id
        assert guest.post(f"{route}/history").json()["run_id"] == guest_id
        newest, older = guest.get("/api/runs").json()
        assert newest["run_id"] == guest_id and newest["created_at"] == times[3]
        assert older["run_id"] == other_id
        assert member.get(member_run).json()["created_at"] == times[1]

        assert guest.delete(guest_run).status_code == 204
        assert guest.get(guest_run).status_code == 404
        assert member.get(member_run).status_code == 200
        assert member.delete(member_run).status_code == 204
        assert member.get("/api/runs").json() == []
        assert guest.get(route).json() == curated
        assert guest.post(f"{route}/history").json()["run_id"] == guest_id
        assert guest.get("/api/runs").json()[0]["run_id"] == guest_id


def test_guests_are_isolated_across_browsers_for_history_settings_and_profiles(web):
    app, path = web
    settings = "/api/settings"
    profiles = f"{settings}/profiles"
    runs = "/api/runs"
    with TestClient(app) as guest_a, TestClient(app) as guest_b:
        tokens = []
        for browser in (guest_a, guest_b):
            home = browser.get("/")
            assert home.status_code == 200
            cookie = SimpleCookie(home.headers["set-cookie"])[server._GUEST_COOKIE]
            assert cookie["httponly"] and cookie["samesite"] == "lax"
            assert cookie["path"] == "/" and cookie["max-age"] == str(server._GUEST_MAX_AGE)
            assert not cookie["secure"]
            assert server._valid_guest_token(cookie.value)
            assert browser.cookies[server._GUEST_COOKIE] == cookie.value
            assert "set-cookie" not in browser.get("/").headers
            tokens.append(cookie.value)
        assert tokens[0] != tokens[1]

        saved = guest_a.post(settings, json={**_PROVIDER, "api_key": _KEY})
        assert saved.is_success and saved.json()["has_api_key"]
        profile = guest_a.post(
            profiles, json={**_PROVIDER, "name": "Guest profile", "api_key": _KEY}
        )
        assert profile.is_success
        profile_id = profile.json()["profile_id"]
        profile_url = f"{profiles}/{profile_id}"
        showcase = guest_a.post("/api/showcases/llm-agent-memory-en/history")
        assert showcase.is_success
        research = guest_a.post(
            "/api/research", json={"topic": "SWE-bench", "mock": True, "compare": False}
        )
        assert research.is_success and research.json()["mode"] == "demo"
        run_ids = {showcase.json()["run_id"], research.json()["run_id"]}
        assert len(run_ids) == 2

        assert guest_b.get(runs).json() == []
        assert guest_b.get(profiles).json() == []
        assert guest_b.get(settings).json()["has_api_key"] is False
        for run_id in run_ids:
            run_url = f"{runs}/{run_id}"
            assert guest_b.get(run_url).status_code == guest_b.delete(run_url).status_code == 404
        assert guest_b.get(profile_url).status_code == 404
        assert guest_b.delete(profile_url).status_code == 404
        assert {run["run_id"] for run in guest_a.get(runs).json()} == run_ids
        assert guest_a.get(profile_url).json() == profile.json()

    storage = server.Storage(path)
    for malformed in ("guest", "user:1"):
        storage.save_api_settings(malformed, **_PROVIDER, replacement=_KEY)
        storage.save_run(malformed, {**research.json(), "run_id": f"seeded-{malformed}"})
        with TestClient(app, base_url="https://testserver") as browser:
            response = browser.get(
                settings, headers={"Cookie": f"{server._GUEST_COOKIE}={malformed}"}
            )
            cookie = SimpleCookie(response.headers["set-cookie"])[server._GUEST_COOKIE]
            assert server._valid_guest_token(cookie.value)
            assert cookie.value not in tokens
            assert cookie["secure"] and cookie["httponly"]
            assert response.json()["has_api_key"] is False
            assert browser.get(runs).json() == []
            assert browser.get(profiles).json() == []


def test_icp_beian_footer_renders_when_configured(tmp_path, monkeypatch):
    monkeypatch.setenv("SCHOLARTREE_ICP_BEIAN", "示例ICP备00000000号-1")
    monkeypatch.delenv("SCHOLARTREE_MPS_BEIAN", raising=False)
    monkeypatch.setattr(server, "_DATA", tmp_path / "data")
    app = server.create_app(tmp_path / "beian.sqlite")
    with TestClient(app) as client:
        html = client.get("/").text
    assert "<!--ICP_FOOTER-->" not in html
    assert '<footer class="site-footer">' in html
    assert 'href="https://beian.miit.gov.cn/"' in html
    assert "示例ICP备00000000号-1</a></footer>" in html
