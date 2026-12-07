from app.ingest import fixed_split, recursive_split
from app.retriever import rrf_fuse, tokenize

TEXT = ("Machine learning is a field of AI. " * 40 + "\n\n") * 5


def test_recursive_split_respects_size():
    chunks = recursive_split(TEXT, chunk_size=300, overlap=40)
    assert len(chunks) > 1
    assert all(len(c) <= 300 + 40 + 1 for c in chunks)


def test_short_text_single_chunk():
    assert recursive_split("hello world", 100, 10) == ["hello world"]


def test_fixed_split_overlap():
    chunks = fixed_split("a" * 1000, chunk_size=400, overlap=100)
    assert len(chunks) >= 3


def test_rrf_prefers_docs_ranked_well_in_both():
    fused = rrf_fuse([[1, 2, 3], [3, 1, 2]])
    assert fused[0][0] == 1


def test_tokenize():
    assert tokenize("Hello, World!") == ["hello", "world"]
