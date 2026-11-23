import numpy as np

from autoresearch import text_cache


class FakeClap:
    calls = []

    def __init__(self, device=None, *, revision=None):
        pass

    def embed_text(self, texts):
        FakeClap.calls.append(list(texts))
        out = np.array([[len(t), 1.0] + [0.0] * 510 for t in texts], "float32")
        return out / np.linalg.norm(out, axis=1, keepdims=True)


def test_cache_hits_and_order(monkeypatch, tmp_path):
    FakeClap.calls = []
    monkeypatch.setattr(text_cache, "Clap", FakeClap)
    enc = text_cache.TextEncoder(cache_dir=tmp_path)
    a = enc.encode(["aa", "b", "cccc"])
    assert a.shape == (3, 512) and FakeClap.calls == [["aa", "b", "cccc"]]
    b = text_cache.TextEncoder(cache_dir=tmp_path).encode(["cccc", "aa", "b", "aa"])
    assert len(FakeClap.calls) == 1  # no new model call
    assert np.allclose(b, a[[2, 0, 1, 0]])
    text_cache.TextEncoder(cache_dir=tmp_path).encode(["new", "aa"])
    assert FakeClap.calls[-1] == ["new"]


def test_batches_of_256(monkeypatch, tmp_path):
    FakeClap.calls = []
    monkeypatch.setattr(text_cache, "Clap", FakeClap)
    text_cache.TextEncoder(cache_dir=tmp_path).encode([str(i) for i in range(300)])
    assert [len(c) for c in FakeClap.calls] == [256, 44]


def test_empty(monkeypatch, tmp_path):
    monkeypatch.setattr(text_cache, "Clap", FakeClap)
    assert text_cache.TextEncoder(cache_dir=tmp_path).encode([]).shape == (0, 512)
