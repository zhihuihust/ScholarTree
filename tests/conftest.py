import pytest


@pytest.fixture(autouse=True)
def _isolate_arxiv_cache(tmp_path, monkeypatch):
    monkeypatch.setenv("SCHOLARTREE_ARXIV_CACHE_DIR", str(tmp_path / "arxiv_cache"))
