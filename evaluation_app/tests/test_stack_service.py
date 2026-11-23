"""Stack serving: bundle export/verify, per-request cfg, Example construction, worker endpoint (toy data)."""
import hashlib
import json
import os
import sqlite3
import subprocess
import sys

import numpy as np
import pytest
import scipy.sparse as sp

from autoresearch.text_cache import CLAP_REVISION
from evaluation.train_matrix import STAMP_KEYS, TrainMatrix, _save, cache_stamp, clear_preloaded, load_train_matrix
from evaluation_app import stack_service as S
from evaluation_app.retrieval_service import Catalog, build_lookup, make_worker, warm_in_background
from experiments.autoresearch.methods import adapter, cooc, title
from retrieval import EmbeddingCatalog, IndexConfig, RetrievalIndex

N, D = 30, 8
IDS = [f"t{i:02d}" for i in range(N)]
CKPT = "autoresearch/checkpoints/adapter-9c18197c81d1"
NAMES = ["rock party", "rock classics", "chill party", "chill vibes", "road trip", "road rock"]


def _sha(ids):
    return hashlib.sha256("\n".join(ids).encode()).hexdigest()


def _isrc(i):
    return f"USABC24{i:05d}"


def _vectors():
    v = np.random.default_rng(0).normal(size=(N, D)).astype("float32")
    return v / np.linalg.norm(v, axis=1, keepdims=True)


def fake_encode(texts):
    out = np.stack([np.random.default_rng(int(hashlib.md5(t.encode()).hexdigest()[:8], 16)).normal(size=D)
                    for t in texts]).astype("float32")
    return out / np.linalg.norm(out, axis=1, keepdims=True)


@pytest.fixture
def data_root(tmp_path, monkeypatch):
    """Tiny $MLIP_DATA: catalog ids, train matrix + occurrences caches, identity adapter checkpoint."""
    monkeypatch.setenv("MLIP_DATA", str(tmp_path / "unused"))   # restored after load_bundle changes it
    root = tmp_path / "data"
    (root / "serving" / "index").mkdir(parents=True)
    (root / "serving" / "index" / "catalog.json").write_text(json.dumps(IDS))
    rng = np.random.default_rng(1)
    pls = [rng.choice(N - 1, size=rng.integers(3, 8), replace=False) for _ in range(40)]
    rows = np.repeat(np.arange(len(pls)), [len(p) for p in pls])
    X = sp.csr_matrix((np.ones(len(rows), "float32"), (rows, np.concatenate(pls))), shape=(len(pls), N))
    tm = TrainMatrix(X, [NAMES[i % len(NAMES)] for i in range(len(pls))], np.arange(len(pls)),
                     np.zeros(len(pls), "int64"))
    stamp = {"archive_sha256": "a", "exclude_pids_sha256": "e", "ids_sha256": _sha(IDS)}
    _save(root / "cache" / f"train-matrix-{_sha(IDS)[:16]}.npz", tm, stamp)
    np.save(root / "cache" / "occurrences-train.npy", np.asarray(X.sum(axis=0)).ravel().astype("int64"))
    (root / "cache" / "occurrences-train.json").write_text(json.dumps(stamp))
    ck = root / CKPT
    ck.mkdir(parents=True)
    (ck / "meta.json").write_text(json.dumps({"config": {"arch": "linear", "clap_revision": CLAP_REVISION},
                                              "train_matrix_stamp": {**stamp, "n_ids": N}}))
    np.savez(ck / "weights.npz", lin_weight=np.eye(D), lin_bias=np.zeros(D))
    yield root
    clear_preloaded()
    for mod in (adapter, cooc, title):
        mod._CACHE.clear()


@pytest.fixture
def bundle(data_root, tmp_path):
    return S.export_bundle(tmp_path / "bundle", data=data_root)


@pytest.fixture
def catalog(tmp_path):
    source = tmp_path / "tracks.sqlite"
    with sqlite3.connect(source) as db:
        db.execute("CREATE TABLE tracks (id, title, artist, duration, isrc)")
        db.executemany("INSERT INTO tracks VALUES (?,?,?,?,?)",
                       [(t, "" if i == N - 1 else f"Song {i}", f"Artist {i}", 200, _isrc(i))
                        for i, t in enumerate(IDS)])
    build_lookup(source, tmp_path / "lookup.sqlite")
    index = RetrievalIndex.build(EmbeddingCatalog(IDS, _vectors()), IndexConfig("exact"))
    return Catalog(index, tmp_path / "lookup.sqlite")


@pytest.fixture
def rec(catalog, bundle):
    r = S.StackRecommender(catalog, bundle, fake_encode)
    r.warm()
    return r


def seed(i, vid=None):
    return {"video_id": vid or f"vid{i:08d}", "title": f"Song {i}", "artists": [f"Artist {i}"], "duration_seconds": 200}


UNMATCHED = {"video_id": "unmatched01", "title": "Nothing Here", "artists": ["Nobody"]}


def _rewrite(bundle, rel, edit):
    path = bundle / rel
    path.write_text(json.dumps(edit(json.loads(path.read_text()))))
    listed = [line.split("  ", 1)[1] for line in (bundle / "SHA256SUMS").read_text().splitlines()]
    (bundle / "SHA256SUMS").unlink()
    S.write_checksums(bundle, listed)


# --- bundle -------------------------------------------------------------------------------

def test_export_layout_stack_json_and_checksums(bundle):
    h = _sha(IDS)[:16]
    files = {str(p.relative_to(bundle)) for p in bundle.rglob("*") if p.is_file()}
    assert files == {f"cache/train-matrix-{h}.npz", f"cache/train-matrix-{h}.json", "cache/occurrences-train.npy",
                     "cache/occurrences-train.json", f"{CKPT}/weights.npz", f"{CKPT}/meta.json",
                     "stack.json", "SHA256SUMS"}
    sums = dict(reversed(line.split("  ", 1)) for line in (bundle / "SHA256SUMS").read_text().splitlines())
    assert set(sums) == files - {"SHA256SUMS"}
    assert sums["stack.json"] == hashlib.sha256((bundle / "stack.json").read_bytes()).hexdigest()
    cfg = json.loads((bundle / "stack.json").read_text())
    assert cfg["norm_seeds"] == "rrf" and cfg["norm_both"] == "max" and cfg["clap_revision"] == CLAP_REVISION
    assert cfg["method"] == "experiments.autoresearch.methods.stack:stack"
    assert cfg["w5"] == 0.25 and cfg["w20"] == 0.1 and cfg["fallback_opts"]["checkpoint"] == CKPT
    assert not {"norm", "name", "split", "mode", "catalog", "seed"} & set(cfg)


def test_export_refuses_nonempty_out(data_root, tmp_path):
    (tmp_path / "out").mkdir()
    (tmp_path / "out" / "x").write_text("")
    with pytest.raises(FileExistsError):
        S.export_bundle(tmp_path / "out", data=data_root)


def test_load_bundle_points_data_at_bundle_and_preloads(bundle):
    cfg = S.load_bundle(bundle, IDS)
    assert cfg["cand_k"] == 500
    assert os.environ["MLIP_DATA"] == str(bundle.resolve())
    assert load_train_matrix(IDS).X.shape == (40, N)
    assert cache_stamp(IDS)["ids_sha256"] == _sha(IDS)


def _bad_checksum(b):
    with open(b / "cache" / "occurrences-train.npy", "ab") as f:
        f.write(b"\0")


def _unlisted(b):
    lines = (b / "SHA256SUMS").read_text().splitlines()
    (b / "SHA256SUMS").write_text("".join(l + "\n" for l in lines if "weights.npz" not in l))


@pytest.mark.parametrize("break_it, ids, match", [
    (_bad_checksum, IDS, "checksum"),
    (_unlisted, IDS, "SHA256SUMS"),
    (lambda b: None, IDS[::-1], "ids"),
    (lambda b: _rewrite(b, f"{CKPT}/meta.json", lambda m: {**m, "config": {**m["config"], "clap_revision": "x"}}),
     IDS, "CLAP"),
    (lambda b: _rewrite(b, f"{CKPT}/meta.json",
                        lambda m: {**m, "train_matrix_stamp": {**m["train_matrix_stamp"], "n_ids": N + 1}}),
     IDS, "n_ids"),
    (lambda b: _rewrite(b, f"{CKPT}/meta.json",
                        lambda m: {**m, "train_matrix_stamp": {**m["train_matrix_stamp"], "archive_sha256": "z"}}),
     IDS, "stamp"),
])
def test_load_bundle_refusals(bundle, break_it, ids, match):
    break_it(bundle)
    before = os.environ["MLIP_DATA"]
    with pytest.raises(ValueError, match=match):
        S.load_bundle(bundle, ids)
    assert os.environ["MLIP_DATA"] == before


def test_legacy_adapter_stamp_without_n_ids_accepted(bundle):
    _rewrite(bundle, f"{CKPT}/meta.json", lambda m: {**m, "train_matrix_stamp": {
        k: m["train_matrix_stamp"][k] for k in STAMP_KEYS}})
    assert S.load_bundle(bundle, IDS)["k_out"] == 50


# --- per-request logic --------------------------------------------------------------------

def _ex(prompt, n_keys, n_seeds=None):
    meta = {"n_seeds": n_keys if n_seeds is None else n_seeds}
    return S.Example("serve", "", prompt, ("t00",) * min(n_keys, 1), ("k",) * n_keys, frozenset(), meta)


@pytest.mark.parametrize("prompt, n, norm, w", [
    ("p", 5, "max", 0.25), (None, 5, "rrf", 0.25), ("p", 0, "rrf", 0.25),
    ("p", 12, "max", 0.25), ("p", 13, "max", 0.1), (None, 20, "rrf", 0.1)])
def test_request_cfg_norm_and_weight(bundle, prompt, n, norm, w):
    base = json.loads((bundle / "stack.json").read_text())
    cfg = S.request_cfg(base, _ex(prompt, n))
    assert (cfg["norm"], cfg["w"], cfg["k_out"]) == (norm, w, 50)
    assert "w5" not in cfg and "w20" not in cfg and "w5" in base


def test_build_example_order_unmatched_and_video_ids(catalog):
    seeds = [seed(4), UNMATCHED, seed(2)]
    ex = S.build_example(catalog, "Road Trip", seeds)
    assert ex.prompt == "Road Trip" and ex.seed_ids == ("t04", "t02")
    assert ex.seed_keys == (f"isrc:{_isrc(4)}", "yt:unmatched01", f"isrc:{_isrc(2)}")
    assert ex.meta == {"n_seeds": 3, "seed_video_ids": ["vid00000004", "unmatched01", "vid00000002"]}
    assert ex.hidden_keys == frozenset() and S.build_example(catalog, "", []).prompt is None


def test_recommend_excludes_seeds_and_exclusions(rec):
    seeds = [seed(i) for i in range(5)] + [UNMATCHED]
    first = rec.recommend("rock party", seeds, [])
    assert 0 < len(first) <= 15 and set(first[0]) == {"title", "artist", "duration_seconds", "recording_key"}
    keys = [t["recording_key"] for t in first]
    assert len(set(keys)) == len(keys)
    assert not set(keys) & {f"isrc:{_isrc(i)}" for i in range(5)}
    assert f"isrc:{_isrc(N - 1)}" not in keys   # empty title skipped
    again = rec.recommend("rock party", seeds, keys[:3])
    assert not set(keys[:3]) & {t["recording_key"] for t in again}


def test_recommend_output_k_and_prompt_only_branches(rec):
    assert len(rec.recommend("rock party", [], [], output_k=3)) == 3
    before = rec.branches.get("none/adapter", 0)
    assert rec.recommend("zzqx unmatched words", [], [])   # adapter fallback
    assert rec.branches["none/adapter"] == before + 1
    assert rec.recommend(None, [seed(1), seed(3)], [])
    assert sum(rec.branches.values()) >= 5 and "none/title" in rec.branches


def test_run_stack_returns_rows_and_branches(rec):
    rows, branches = S.run_stack(_ex(None, 1), rec.store, rec.ctx, rec.cfg)
    assert rows and all(isinstance(r, int) for r in rows) and branches == {"warm/none": 1}


def test_init_loads_adapter_checkpoint_before_warm_up(catalog, bundle, monkeypatch):
    stack = S.StackRecommender(catalog, bundle, fake_encode)
    assert not stack.ready and any(key[0] == CKPT for key in adapter._CACHE)

    def broken(path, store):
        raise ValueError("bad checkpoint")
    monkeypatch.setattr(S.adapter, "load_checkpoint", broken)
    with pytest.raises(ValueError, match="bad checkpoint"):
        S.StackRecommender(catalog, bundle, fake_encode)


def test_warm_checks_encoder_revision(catalog, bundle):
    stack = S.StackRecommender(catalog, bundle, fake_encode, encoder_revision=lambda: "other")
    with pytest.raises(ValueError, match="revision"):
        stack.warm()
    assert not stack.ready
    stack = S.StackRecommender(catalog, bundle, fake_encode, encoder_revision=lambda: CLAP_REVISION)
    stack.warm()
    assert stack.ready


def test_http_encoder_revision_reads_health(monkeypatch):
    class Resp(_Ok):
        def json(self):
            return {"ready": True, "revision": "abc"}
    monkeypatch.setattr(S.requests, "get", lambda url, timeout: Resp())
    assert S.http_encoder_revision("http://enc")() == "abc"

    def fail(*a, **k):
        raise S.requests.ConnectionError("x")
    monkeypatch.setattr(S.requests, "get", fail)
    with pytest.raises(S.EncoderUnavailable):
        S.http_encoder_revision("http://enc")()


class _WarmStub:
    def __init__(self, failures):
        self.failures, self.ready = list(failures), False

    def warm(self):
        if self.failures:
            raise self.failures.pop(0)
        self.ready = True


def test_warm_loop_retries_encoder_then_succeeds():
    exits = []
    stub = _WarmStub([S.EncoderUnavailable("starting"), S.EncoderUnavailable("starting")])
    warm_in_background(stub, retry_seconds=0, exit=exits.append).join(5)
    assert stub.ready and exits == []


def test_warm_loop_exits_on_other_failures_without_logging_details(capsys):
    exits = []
    stub = _WarmStub([S.EncoderUnavailable("starting"), RuntimeError("private prompt text")])
    warm_in_background(stub, retry_seconds=0, exit=exits.append).join(5)
    out = capsys.readouterr()
    assert exits == [1] and not stub.ready
    assert "RuntimeError" in out.out + out.err and "private prompt text" not in out.out + out.err


# --- worker -------------------------------------------------------------------------------

class _Ok:
    def raise_for_status(self):
        pass


@pytest.fixture
def healthy(monkeypatch):
    monkeypatch.setattr("evaluation_app.retrieval_service.requests.get", lambda *a, **k: _Ok())


def test_endpoint_404_and_health_without_stack(catalog, healthy):
    client = make_worker(catalog, "http://enc", 1).test_client()
    assert client.post("/recommend_stack", json={"prompt": "x", "seeds": [], "exclusions": []}).status_code == 404
    assert client.get("/health").get_json()["stack"] is False


def test_endpoint_ready_not_ready_and_encoder_failure(catalog, bundle, healthy):
    stack = S.StackRecommender(catalog, bundle, fake_encode)
    client = make_worker(catalog, "http://enc", 1, stack=stack).test_client()
    body = {"prompt": "rock party", "seeds": [seed(1)], "exclusions": []}
    assert client.post("/recommend_stack", json=body).status_code == 503
    assert client.get("/health").get_json()["stack"] is False
    stack.warm()
    response = client.post("/recommend_stack", json=body)
    assert response.status_code == 200 and response.get_json()["tracks"]
    health = client.get("/health").get_json()
    assert health["stack"] is True and sum(health["stack_branches"].values()) >= 3

    def down(texts):
        raise S.EncoderUnavailable("down")
    stack.ctx.encode_text = down
    assert client.post("/recommend_stack", json={**body, "prompt": "brand new words"}).status_code == 503


def test_http_encoder_normalises_and_wraps_failures(monkeypatch):
    class Resp(_Ok):
        def json(self):
            return {"vector": [3.0, 4.0]}
    monkeypatch.setattr(S.requests, "post", lambda url, json, timeout: Resp())
    out = S.http_encoder("http://enc")(["a", "b"])
    assert out.dtype == np.float32 and np.allclose(out, [[0.6, 0.8]] * 2)

    def fail(*a, **k):
        raise S.requests.ConnectionError("x")
    monkeypatch.setattr(S.requests, "post", fail)
    with pytest.raises(S.EncoderUnavailable):
        S.http_encoder("http://enc")(["a"])


def test_serving_modules_import_without_torch():
    code = ("import sys, evaluation_app.stack_service, evaluation_app.retrieval_service; "
            "print('torch' in sys.modules)")
    root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True, cwd=root)
    assert out.stdout.strip() == "False"
