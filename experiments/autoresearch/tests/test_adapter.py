"""Adapter / ltr checkpoint guards (train-matrix stamp, id prefix) and the adapter serving map."""
import hashlib
import json
from types import SimpleNamespace

import numpy as np
import pytest

from autoresearch.text_cache import CLAP_REVISION
from experiments.autoresearch.methods import adapter, ltr

FULL = ["m1", "m2", "m3"]
D = 4


def _sha(ids):
    return hashlib.sha256("\n".join(ids).encode()).hexdigest()


STAMP = {"archive_sha256": "a", "exclude_pids_sha256": "e", "ids_sha256": _sha(FULL), "n_ids": len(FULL)}
STORE = SimpleNamespace(ids=FULL)
POOLED = SimpleNamespace(ids=FULL + ["yt:v1", "yt:v2"])   # full+pool: full ids, then pool rows


def _write(tmp_path, stamp, revision=CLAP_REVISION):
    d = tmp_path / "ck"
    d.mkdir()
    meta = {"config": {"arch": "linear", "clap_revision": revision}, "train_matrix_stamp": stamp}
    (d / "meta.json").write_text(json.dumps(meta))
    np.savez(d / "weights.npz", lin_weight=np.eye(D), lin_bias=np.zeros(D))
    return "ck"


@pytest.fixture
def env(tmp_path, monkeypatch):
    import evaluation.train_matrix as tm
    for mod in (adapter, tm, ltr):
        monkeypatch.setattr(mod, "data_path", lambda *p: tmp_path.joinpath(*p))
    cache = tmp_path / "cache"
    cache.mkdir()
    cur = {k: STAMP[k] for k in ("archive_sha256", "exclude_pids_sha256", "ids_sha256")}
    (cache / f"train-matrix-{_sha(FULL)[:16]}.json").write_text(json.dumps(cur))
    adapter._CACHE.clear(); ltr._CACHE.clear()
    return tmp_path


def test_matching_stamp_loads_identity(env):
    ad = adapter.load_checkpoint(_write(env, STAMP), STORE)
    t = np.array([[3.0, 4.0, 0, 0]], "float32")
    np.testing.assert_allclose(adapter.apply_adapter(ad, t), [[0.6, 0.8, 0, 0]], rtol=1e-6)


def test_stale_stamp_refused(env):
    with pytest.raises(RuntimeError, match="stamp"):
        adapter.load_checkpoint(_write(env, {**STAMP, "archive_sha256": "other"}), STORE)


def test_other_clap_revision_refused(env):
    with pytest.raises(RuntimeError, match="CLAP"):
        adapter.load_checkpoint(_write(env, STAMP, revision="old"), STORE)


def test_store_extending_checkpoint_ids_accepted(env):
    """full+pool = the checkpoint's full ids followed by pool rows: the prefix matches."""
    assert adapter.load_checkpoint(_write(env, STAMP), POOLED)["arch"] == "linear"


def test_legacy_stamp_without_n_ids_accepts_pooled_store(env):
    legacy = {k: v for k, v in STAMP.items() if k != "n_ids"}
    assert adapter.load_checkpoint(_write(env, legacy), POOLED)["arch"] == "linear"


def test_legacy_stamp_without_n_ids_accepts_extension_rows(env):
    """full+post2017(+p17test): appended rows carry "p17:"/"p17t:" ids and no "yt:" row."""
    legacy = {k: v for k, v in STAMP.items() if k != "n_ids"}
    extended = SimpleNamespace(ids=FULL + ["p17:a", "p17t:b"])
    assert adapter.load_checkpoint(_write(env, legacy), extended)["arch"] == "linear"


def test_different_ids_refused(env):
    other = SimpleNamespace(ids=["m1", "m2", "mX", "yt:v1"])
    with pytest.raises(RuntimeError, match="stamp"):
        adapter.load_checkpoint(_write(env, STAMP), other)


def test_shorter_store_refused(env):
    with pytest.raises(RuntimeError, match="stamp"):
        adapter.load_checkpoint(_write(env, STAMP), SimpleNamespace(ids=FULL[:2]))


def test_cache_checked_per_store(env):
    """A checkpoint accepted for one store is re-checked for another."""
    path = _write(env, STAMP)
    adapter.load_checkpoint(path, STORE)
    with pytest.raises(RuntimeError, match="stamp"):
        adapter.load_checkpoint(path, SimpleNamespace(ids=["x", "y", "z"]))


def _write_ltr(tmp_path, stamp):
    import pickle
    d = tmp_path / "ltrck"
    d.mkdir()
    meta = {"config": {"features_list": []}, "train_matrix_stamp": stamp}
    (d / "meta.json").write_text(json.dumps(meta))
    (d / "models.pkl").write_bytes(pickle.dumps({"seeds": None}))
    return "ltrck"


def test_ltr_accepts_pooled_store_and_refuses_other_ids(env):
    path = _write_ltr(env, STAMP)
    models, _ = ltr.load_checkpoint(path, POOLED)
    assert models == {"seeds": None}
    with pytest.raises(RuntimeError, match="stamp"):
        ltr.load_checkpoint(path, SimpleNamespace(ids=["a", "b", "c"]))


def test_mlp_zero_residual_is_linear():
    rng = np.random.default_rng(0)
    W = rng.normal(size=(D, D))
    ad = {"arch": "mlp", "lin_weight": W, "lin_bias": np.zeros(D), "mlp_0_weight": rng.normal(size=(8, D)),
          "mlp_0_bias": np.zeros(8), "mlp_2_weight": np.zeros((D, 8)), "mlp_2_bias": np.zeros(D)}
    t = rng.normal(size=(3, D))
    q = t @ W.T
    np.testing.assert_allclose(adapter.apply_adapter(ad, t), q / np.linalg.norm(q, axis=1, keepdims=True),
                               rtol=1e-5)
