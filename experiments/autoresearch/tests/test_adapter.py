"""Adapter checkpoint guard and serving map."""
import json

import numpy as np
import pytest

from autoresearch.text_cache import CLAP_REVISION
from experiments.autoresearch.methods import adapter

STAMP = {"archive_sha256": "a", "exclude_pids_sha256": "e", "ids_sha256": "i"}
D = 4


def _write(tmp_path, stamp, revision=CLAP_REVISION):
    d = tmp_path / "ck"
    d.mkdir()
    meta = {"config": {"arch": "linear", "clap_revision": revision}, "train_matrix_stamp": stamp}
    (d / "meta.json").write_text(json.dumps(meta))
    np.savez(d / "weights.npz", lin_weight=np.eye(D), lin_bias=np.zeros(D))
    return "ck"


@pytest.fixture
def env(tmp_path, monkeypatch):
    monkeypatch.setattr(adapter, "data_path", lambda *p: tmp_path.joinpath(*p))
    import experiments.autoresearch.train_ltr as tl
    monkeypatch.setattr(tl, "train_stamp", lambda store: STAMP)
    adapter._CACHE.clear()
    return tmp_path


def test_matching_stamp_loads_identity(env):
    ad = adapter.load_checkpoint(_write(env, STAMP), store=None)
    t = np.array([[3.0, 4.0, 0, 0]], "float32")
    np.testing.assert_allclose(adapter.apply_adapter(ad, t), [[0.6, 0.8, 0, 0]], rtol=1e-6)


def test_stale_stamp_refused(env):
    with pytest.raises(RuntimeError, match="stamp"):
        adapter.load_checkpoint(_write(env, {**STAMP, "archive_sha256": "other"}), store=None)


def test_other_clap_revision_refused(env):
    with pytest.raises(RuntimeError, match="CLAP"):
        adapter.load_checkpoint(_write(env, STAMP, revision="old"), store=None)


def test_mlp_zero_residual_is_linear():
    rng = np.random.default_rng(0)
    W = rng.normal(size=(D, D))
    ad = {"arch": "mlp", "lin_weight": W, "lin_bias": np.zeros(D), "mlp_0_weight": rng.normal(size=(8, D)),
          "mlp_0_bias": np.zeros(8), "mlp_2_weight": np.zeros((D, 8)), "mlp_2_bias": np.zeros(D)}
    t = rng.normal(size=(3, D))
    q = t @ W.T
    np.testing.assert_allclose(adapter.apply_adapter(ad, t), q / np.linalg.norm(q, axis=1, keepdims=True),
                               rtol=1e-5)
