import io
import json
import math
import shutil
import sys
import tarfile
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from scholartree.rag import hybrid_retriever
from scholartree.rag.chunker import DocumentChunk, chunk_paper, load_sample_papers
from scholartree.rag.hybrid_retriever import (
    BGEEmbedder,
    BGEReranker,
    HashingTFIDFEmbedder,
    HybridRetriever,
    LexicalReranker,
    adaptive_cutoff,
)
from scripts import build_qasper_index
from scripts.build_qasper_index import load_qasper, qasper_paper


def chunk(chunk_id, content, **overrides):
    return DocumentChunk(
        **{
            "chunk_id": chunk_id,
            "paper_id": "paper",
            "title": "Paper",
            "section": "Method",
            "chunk_type": "text",
            "content": content,
            **overrides,
        }
    )


def test_chunker_has_stable_ids_overlap_and_atomic_tables():
    prose = "0123456789" * 7
    markdown = "| Value |\n| --- |\n" + "\n".join(f"| {i} |" for i in range(30))
    paper = {
        "paper_id": "p1",
        "title": "Paper",
        "year": 2024,
        "abstract": "Intro.",
        "sections": [{"heading": "Results", "text": prose}],
        "tables": [{"caption": "All metrics", "markdown": markdown}],
    }
    chunks = chunk_paper(paper, max_chars=20, overlap=5)
    assert chunks == chunk_paper(paper, max_chars=20, overlap=5)
    assert chunks[0].chunk_id == "p1::sec_1_chunk_1"
    assert chunks[0].section == "Abstract"
    text = chunks[1:-1]
    assert all(len(item.content) <= 20 and item.year == 2024 for item in text)
    assert text[0].chunk_id == "p1::sec_2_chunk_1"
    assert text[0].content + "".join(item.content[5:] for item in text[1:]) == prose
    table = chunks[-1]
    assert table.chunk_id == "p1::table_1"
    assert table.chunk_type == "table"
    assert table.content == f"All metrics\n\n{markdown}"
    for size, overlap in ((0, 0), (5, 5), (5, -1)):
        with pytest.raises(ValueError):
            chunk_paper(paper, max_chars=size, overlap=overlap)


def test_offline_vectors_and_lexical_table_boost():
    embedder = HashingTFIDFEmbedder(dimensions=256)
    vectors = embedder.embed(["SWE-bench token cost", "MMLU accuracy", ""])
    assert vectors == HashingTFIDFEmbedder(256).embed(["SWE-bench token cost", "MMLU accuracy", ""])
    assert vectors[0] != vectors[1]
    assert math.sqrt(sum(value**2 for value in vectors[0])) == pytest.approx(1.0)
    assert vectors[2] == [0.0] * 256
    scores = LexicalReranker().score(
        "token cost 0.70",
        [
            chunk("text", "token cost 0.70"),
            chunk("table", "token cost 0.70", chunk_type="table"),
            chunk("other", "unrelated"),
        ],
    )
    assert scores[1] > scores[0] > scores[2]


def test_real_sparse_and_dense_ranks_fuse_then_rerank(tmp_path):
    class ControlledEmbedder:
        def embed(self, texts):
            vectors = {
                "needle": [-1.0, 0.0],
                "carrot": [1.0, 0.0],
                "celery": [0.8, 0.6],
                "potato": [0.0, 1.0],
            }
            return [vectors[text.split()[-1]] if "\n" in text else [1.0, 0.0] for text in texts]

    reranker = Mock()
    reranker.score.side_effect = lambda query, chunks: [
        1.0 if query in item.content else -1.0 for item in chunks
    ]
    engine = HybridRetriever(tmp_path, embedder=ControlledEmbedder(), reranker=reranker)
    assert engine.default_min_score() is None
    assert (
        engine.index_chunks(
            [chunk("a", "needle"), chunk("b", "carrot"), chunk("c", "celery"), chunk("d", "potato")]
        )
        == 4
    )
    hits = engine.search("needle", top_k=2, candidate_k=2)
    assert [item.chunk_id for item in reranker.score.call_args.args[1]] == ["b", "a"]
    assert [hit.chunk_id for hit in hits] == ["a", "b"]
    assert (hits[0].bm25_rank, hits[0].dense_rank) == (1, None)
    assert (hits[1].bm25_rank, hits[1].dense_rank) == (2, 1)
    assert hits[0].rrf_score == pytest.approx(1 / 61)
    assert hits[1].rrf_score == pytest.approx(1 / 62 + 1 / 61)
    assert hits[0].rerank_score > hits[1].rerank_score

    hits = engine.search("celery", top_k=2, candidate_k=2, rrf_k=10)
    assert [hit.chunk_id for hit in hits] == ["c", "b"]
    assert (hits[1].bm25_rank, hits[1].dense_rank) == (None, 1)
    assert hits[1].rrf_score == pytest.approx(1 / 11)


def test_lexical_search_filters_low_overlap_with_explicit_cutoff(tmp_path):
    engine = HybridRetriever(tmp_path)
    query = "agent memory retrieval benchmark"
    engine.index_chunks(
        [
            chunk("relevant", "Agent memory"),
            chunk("low-overlap", "LSTM memory for speech"),
            chunk("unrelated", "Acoustic segmentation"),
        ]
    )

    cutoff = engine.default_min_score()
    assert cutoff == 0.5
    (hit,) = engine.search(query, top_k=8, min_score=cutoff)
    assert (hit.chunk_id, hit.rerank_score) == ("relevant", 0.5)
    assert engine.search("weather forecasts", top_k=8, min_score=cutoff) == []
    assert engine.search(query, min_score=0.75) == []
    expected = ["relevant", "low-overlap", "unrelated"]
    assert [hit.chunk_id for hit in engine.search(query, top_k=8)] == expected
    for min_score in (0.0, None):
        hits = engine.search(query, top_k=8, min_score=min_score)
        assert [hit.chunk_id for hit in hits] == expected


@pytest.mark.parametrize(
    ("scores", "options", "expected"),
    [
        ([1.0, 0.95, 0.65, 0.1], {"max_k": 3}, 3),
        ([1.0, 0.64, 0.2], {"max_k": 3}, 1),
        ([1.0, 0.64, 0.2], {"max_k": 3, "min_k": 2}, 2),
        ([-1.0, -2.0, -4.0, -4.1], {"max_k": 4}, 3),
        ([0.0, -1.0, -1.1], {"max_k": 3, "max_logit_drop": 1.0}, 2),
        ([1.0], {"max_k": 0}, 0),
        ([], {"max_k": 3}, 0),
    ],
)
def test_adaptive_cutoff(scores, options, expected):
    ranked = [(chunk(str(i), "content"), score) for i, score in enumerate(scores)]
    assert adaptive_cutoff(ranked, **options) == ranked[:expected]


def test_adaptive_search_preserves_fixed_top_k_and_honors_min_k(tmp_path):
    scores = {"a": 1.0, "b": 0.9, "c": 0.4, "d": 0.1}
    reranker = Mock()
    reranker.score.side_effect = lambda _, chunks: [scores[item.chunk_id] for item in chunks]
    engine = HybridRetriever(tmp_path, reranker=reranker)
    engine.index_chunks([chunk(key, "matching content") for key in scores])

    fixed = engine.search("matching", top_k=4, adaptive=False)
    assert [hit.chunk_id for hit in fixed] == list(scores)
    assert engine.search("matching", top_k=4) == fixed
    assert engine.search("matching", top_k=4, adaptive=True) == fixed[:2]
    assert engine.search("matching", top_k=4, adaptive=True, min_k=3) == fixed[:3]
    assert engine.search("matching", top_k=4, adaptive=True, min_k=4, min_score=0.5) == fixed[:2]
    for options in ({"min_k": -1}, {"score_drop_ratio": 0}, {"score_drop_ratio": 1.1}):
        with pytest.raises(ValueError):
            engine.search("matching", **options)


def test_bge_search_filters_negative_logits_with_explicit_cutoff(tmp_path, monkeypatch):
    reranker = BGEReranker()
    logits = {"positive": 1.2, "zero": 0.0, "negative": -0.1}
    monkeypatch.setattr(
        reranker, "score", lambda query, chunks: [logits[item.chunk_id] for item in chunks]
    )
    engine = HybridRetriever(tmp_path, reranker=reranker)
    engine.index_chunks([chunk(chunk_id, chunk_id) for chunk_id in logits])

    cutoff = engine.default_min_score()
    assert cutoff == 0.0
    hits = engine.search("agent memory", top_k=8, min_score=cutoff)
    assert [(hit.chunk_id, hit.rerank_score) for hit in hits] == [("positive", 1.2), ("zero", 0.0)]
    hits = engine.search("agent memory", top_k=8)
    assert [hit.chunk_id for hit in hits] == ["positive", "zero", "negative"]


def test_sample_index_reopens_updates_and_recovers_sparse_snapshot(tmp_path):
    papers = load_sample_papers()
    assert len(papers) == 6
    engine = HybridRetriever(tmp_path)
    assert engine.chunk_count == 0
    assert engine.search("Agentless") == []
    assert engine.index_chunks([]) == 0
    documents = [passage for paper in papers for passage in chunk_paper(paper)]
    assert engine.index_chunks(documents) == len(documents)
    assert engine.index_chunks(documents) == len(documents)
    assert engine.chunk_count == len(documents)
    query = "Agentless SWE-bench Lite token cost"
    hit = engine.search(query, top_k=1)[0]
    assert (hit.chunk_id, hit.chunk_type) == ("2407.01489::table_1", "table")
    assert "32.00" in hit.content and "78166" in hit.content
    assert engine.search(" ") == engine.search(query, top_k=0) == []
    with pytest.raises(ValueError):
        engine.search(query, rrf_k=-1)
    with pytest.raises(ValueError, match="separate index directory"):
        HybridRetriever(tmp_path, embedding_backend="bge-m3")

    reopened = HybridRetriever(tmp_path)
    assert reopened.search(query, top_k=1)[0] == hit
    replacement = next(item for item in documents if item.chunk_id == hit.chunk_id)
    engine.index_chunks([replacement.model_copy(update={"year": None})])
    assert reopened.search(query, top_k=1)[0].year is None
    snapshot = tmp_path / "bm25_corpus.json"
    snapshot.write_text("invalid", encoding="utf-8")
    assert reopened.search(query, top_k=1)[0].year is None
    assert len(json.loads(snapshot.read_bytes())) == len(documents)


def test_interrupted_batch_can_be_recovered_and_retried(tmp_path, monkeypatch):
    real_embedder = HashingTFIDFEmbedder()
    embedder = Mock(wraps=real_embedder)
    engine = HybridRetriever(tmp_path, embedder=embedder)
    monkeypatch.setattr(hybrid_retriever, "_BATCH_SIZE", 1)
    embedder.embed.side_effect = [real_embedder.embed(["one"]), RuntimeError("simulated failure")]
    documents = [chunk("a", "one"), chunk("b", "two")]
    with pytest.raises(RuntimeError, match="simulated failure"):
        engine.index_chunks(documents)
    assert engine.chunk_count == 1
    assert not (tmp_path / "bm25_corpus.json").exists()
    embedder.embed.side_effect = None
    assert [hit.chunk_id for hit in engine.search("one")] == ["a"]
    assert engine.index_chunks(documents) == engine.chunk_count == 2


@pytest.mark.parametrize(
    ("system", "machine", "mps", "cuda", "expected"),
    [
        ("Darwin", "arm64", True, True, "mps"),
        ("Darwin", "arm64", False, False, "cpu"),
        ("Linux", "x86_64", True, True, "cuda"),
        ("Linux", "x86_64", False, False, "cpu"),
    ],
)
def test_bge_models_load_lazily_with_device_selection(
    monkeypatch, system, machine, mps, cuda, expected
):
    torch = SimpleNamespace(
        backends=SimpleNamespace(mps=SimpleNamespace(is_available=lambda: mps)),
        cuda=SimpleNamespace(is_available=lambda: cuda),
    )
    embeddings = Mock()
    embeddings.encode.return_value.tolist.return_value = [[1.0]]
    cross_encoder = Mock()
    cross_encoder.predict.return_value = [0.9]
    sentence_transformer = Mock(return_value=embeddings)
    cross_encoder_factory = Mock(return_value=cross_encoder)
    monkeypatch.setitem(sys.modules, "torch", torch)
    monkeypatch.setitem(
        sys.modules,
        "sentence_transformers",
        SimpleNamespace(
            SentenceTransformer=sentence_transformer, CrossEncoder=cross_encoder_factory
        ),
    )
    monkeypatch.setattr(hybrid_retriever.platform, "system", lambda: system)
    monkeypatch.setattr(hybrid_retriever.platform, "machine", lambda: machine)
    embedder, reranker = BGEEmbedder(), BGEReranker()
    sentence_transformer.assert_not_called()
    cross_encoder_factory.assert_not_called()
    for _ in range(2):
        assert embedder.embed(["query"]) == [[1.0]]
        assert reranker.score("query", [chunk("x", "document")]) == [0.9]
    sentence_transformer.assert_called_once_with("BAAI/bge-m3", device=expected)
    cross_encoder_factory.assert_called_once_with("BAAI/bge-reranker-v2-m3", device=expected)
    assert embeddings.encode.call_args.kwargs["normalize_embeddings"] is True


def test_missing_optional_ml_dependencies_fail_only_at_inference(monkeypatch):
    monkeypatch.setitem(sys.modules, "sentence_transformers", None)
    embedder, reranker = BGEEmbedder(), BGEReranker()
    assert embedder.embed([]) == reranker.score("", []) == []
    with pytest.raises(RuntimeError, match=r"scholartree\[ml\]"):
        embedder.embed(["query"])
    with pytest.raises(RuntimeError, match=r"scholartree\[ml\]"):
        reranker.score("query", [chunk("x", "document")])


def test_qasper_archive_loader_and_caption_mapping(monkeypatch):
    raw = {
        "id": "q1",
        "title": "Example QASPER record",
        "abstract": "Abstract text.",
        "full_text": {"section_name": ["Results"], "paragraphs": [["A result.", "Another."]]},
        "figures_and_tables": [
            {"caption": "Figure 1: Ablation curve", "file": "figure1.png"},
            {"caption": "Table 1: Benchmark scores", "file": "image2.png", "text": "A | 12"},
        ],
    }
    chunks = chunk_paper(qasper_paper(raw))
    assert chunks[1].content == "A result.\n\nAnother."
    assert chunks[2].section == "Figure" and "figure1.png" in chunks[2].content
    assert chunks[3].chunk_type == "table" and "A | 12" in chunks[3].content

    manager = Mock()
    manager.download.side_effect = lambda url: url

    def iter_archive(url):
        names = ("train", "dev") if "train-dev" in url else ("test",)
        for name in names:
            yield f"qasper-{name}-v0.3.json", io.BytesIO(json.dumps({name: raw}).encode())

    manager.iter_archive.side_effect = iter_archive
    monkeypatch.setitem(sys.modules, "datasets", SimpleNamespace(DownloadManager=lambda: manager))
    assert [paper["paper_id"] for paper in load_qasper()] == ["train", "dev", "test"]


def test_qasper_archive_loader_without_datasets(tmp_path, monkeypatch):
    archives = (
        ("https://example.test/train-dev.tgz", ("train.json", "dev.json")),
        ("https://example.test/test.tgz", ("test.json",)),
    )
    fixtures = {}
    for url, split_files in archives:
        path = tmp_path / url.rsplit("/", 1)[-1]
        fixtures[url] = path
        with tarfile.open(path, "w:gz") as archive:
            for name in (*split_files, "ignored.json"):
                record = {name.removesuffix(".json"): {"title": name, "abstract": "Paper text."}}
                payload = json.dumps(record).encode()
                member = tarfile.TarInfo(f"nested/splits/{name}")
                member.size = len(payload)
                archive.addfile(member, io.BytesIO(payload))

    downloads = []

    def download(url, path):
        assert path.suffix == ".part"
        downloads.append(url)
        shutil.copyfile(fixtures[url], path)

    monkeypatch.setitem(sys.modules, "datasets", None)
    monkeypatch.setenv("SCHOLARTREE_QASPER_CACHE", str(tmp_path / "cache"))
    monkeypatch.setattr(build_qasper_index, "urlretrieve", download)
    monkeypatch.setattr(
        build_qasper_index, "_QASPER_ARCHIVES", [(url, set(names)) for url, names in archives]
    )
    papers = list(load_qasper())
    assert [paper["paper_id"] for paper in papers] == ["train", "dev", "test"]
    assert papers[0]["abstract"] == "Paper text."
    assert list(load_qasper()) == papers
    assert downloads == list(fixtures)
