"""Serve an offline bundle recommender (`stack` or `clap_plus`) inside the CPU retrieval worker (no torch).

Bundle: a directory mirroring the $MLIP_DATA layout with only what the arm's method reads at serve time,
plus `<arm>.json` (method options) and `SHA256SUMS`. `stack` needs the train-matrix cache (npz +
stamp), the train occurrences and the adapter checkpoint; `clap_plus` needs the occurrences, the
adapter checkpoint and only the train-matrix stamp json (the checkpoint guard reads it; no matrix).
Built on the DGX with `python -m evaluation_app.stack_service export --arm ARM --out DIR [--config YAML]`
and verified on load. One bundle (one arm) per worker process: loading sets MLIP_DATA.
"""
import argparse
import ast
import io
import json
import os
import shutil
import threading
from collections import Counter
from contextlib import closing, redirect_stdout
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import numpy as np
import requests
import yaml

from autoresearch.checkpoints import config_checkpoints
from autoresearch.paths import data_root
from autoresearch.provenance import file_hash
from autoresearch.text_cache import CLAP_REVISION   # torch-free: spotify.src.embeddings imports torch lazily
from evaluation.catalog_store import load_occurrences_cache, store_from_parts
from evaluation.examples import Example
from evaluation.run_context import RunContext
from evaluation.train_matrix import STAMP_KEYS, _ids_sha, preload_train_cache
from evaluation_app.retrieval_service import readonly
from experiments.autoresearch.methods import adapter
from experiments.autoresearch.methods.clap_plus import clap_plus
from experiments.autoresearch.methods.stack import stack
from retrieval.gpu_rank import NumpyExactIndex

REPO = Path(__file__).resolve().parents[1]
CONFIGS = REPO / "experiments" / "autoresearch" / "configs"
STACK_CONFIG = CONFIGS / "final-stack-both-s0.5-mpd-test.yaml"
CLAP_PLUS_CONFIG = CONFIGS / "clap_plus-both-w0.3.yaml"   # mpd-dev sweep winner (see methods/clap_plus.py)
DROP = ("name", "split", "mode", "catalog", "seed", "method", "norm")
META_KEYS = ("method", "clap_revision")
NORM_SEEDS, NORM_BOTH = "rrf", "max"
K_OUT = 50
W_SPLIT = 12      # n_seeds <= 12 uses w5, else w20
SUMS = "SHA256SUMS"
WARM_PROMPT = "stack service warm up probe for the playlist lab retrieval worker"   # no exact title match


class EncoderUnavailable(RuntimeError):
    """The CLAP text encoder could not embed a prompt."""


# --- per-arm request options ---------------------------------------------------------------

def stack_request_cfg(base: dict, ex: Example) -> dict:
    """stack cfg for one request: norm by input mode, w by seed-count bucket, k_out 50."""
    cfg = {k: v for k, v in base.items() if k not in ("w5", "w20", "norm_seeds", "norm_both", *META_KEYS)}
    has_seeds = bool(ex.seed_ids or ex.seed_keys)
    n = ex.meta.get("n_seeds")
    n = len(ex.seed_keys) if n is None else n
    cfg["norm"] = base["norm_both"] if ex.prompt is not None and has_seeds else base["norm_seeds"]
    cfg["w"] = base["w5"] if n <= W_SPLIT else base["w20"]
    cfg["k_out"] = K_OUT
    return cfg


def plain_request_cfg(base: dict, ex: Example) -> dict:
    """Method cfg for one request: the bundle options as is (routing is inside the method), k_out 50."""
    return {**{k: v for k, v in base.items() if k not in META_KEYS}, "k_out": K_OUT}


@dataclass(frozen=True)
class ArmSpec:
    method: Callable
    method_path: str          # recorded in <arm>.json and checked on load
    config: Path              # default export config
    train_matrix: bool        # bundle carries (and serving preloads) the train-matrix npz
    request_cfg: Callable
    extra: dict               # options added to <arm>.json besides the config's


ARMS = {
    "stack": ArmSpec(stack, "experiments.autoresearch.methods.stack:stack", STACK_CONFIG, True, stack_request_cfg,
                     {"norm_seeds": NORM_SEEDS, "norm_both": NORM_BOTH}),
    "clap_plus": ArmSpec(clap_plus, "experiments.autoresearch.methods.clap_plus:clap_plus", CLAP_PLUS_CONFIG,
                         False, plain_request_cfg, {}),
}


def request_cfg(arm: str, base: dict, ex: Example) -> dict:
    return ARMS[arm].request_cfg(base, ex)


# --- bundle -------------------------------------------------------------------------------

def arm_options(arm: str, config=None) -> dict:
    """<arm>.json content: the config's method options, arm extras, method path and CLAP revision."""
    spec = ARMS[arm]
    raw = yaml.safe_load(Path(config or spec.config).read_text())
    if raw["method"] != spec.method_path:
        raise ValueError(f"{config or spec.config}: method {raw['method']!r} is not {arm}'s {spec.method_path!r}")
    cfg = {k: v for k, v in raw.items() if k not in DROP}
    return {**cfg, **spec.extra, "method": spec.method_path, "clap_revision": CLAP_REVISION}


def checkpoint_of(cfg: dict) -> str:
    """The single adapter checkpoint (data-root relative dir) named in the options."""
    cks = config_checkpoints(cfg)
    if len(cks) != 1:
        raise ValueError(f"expected one checkpoint in the options, found {cks}")
    return cks[0]


def _train_matrix_files(ids) -> list[str]:
    h = _ids_sha(ids)[:16]
    return [f"cache/train-matrix-{h}.npz", f"cache/train-matrix-{h}.json"]


def bundle_files(ids, cfg, arm="stack") -> list[str]:
    """Data files (relative to the data root) the bundle must carry, besides <arm>.json."""
    ck = checkpoint_of(cfg)
    matrix = _train_matrix_files(ids) if ARMS[arm].train_matrix else _train_matrix_files(ids)[1:]
    return [*matrix, "cache/occurrences-train.npy", "cache/occurrences-train.json",
            f"{ck}/weights.npz", f"{ck}/meta.json"]


def write_checksums(root, rel_paths) -> None:
    """`sha256sum`-format SHA256SUMS in `root` over `rel_paths`."""
    root = Path(root)
    (root / SUMS).write_text("".join(f"{file_hash(root / p)}  {p}\n" for p in rel_paths))


def export_bundle(out, *, arm="stack", config=None, data=None) -> Path:
    """Copy the arm's serve-time files for the full catalog ids from the data root into `out`."""
    out, root = Path(out), Path(data) if data is not None else data_root()
    if out.exists() and any(out.iterdir()):
        raise FileExistsError(f"{out} exists and is not empty")
    ids = json.loads((root / "serving" / "index" / "catalog.json").read_text())
    cfg = arm_options(arm, config)
    files = bundle_files(ids, cfg, arm)
    for rel in files:
        (out / rel).parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(root / rel, out / rel)
    (out / f"{arm}.json").write_text(json.dumps(cfg, indent=1, sort_keys=True))
    write_checksums(out, [*files, f"{arm}.json"])
    verify_bundle(out, ids)
    return out


def bundle_arm(path) -> str:
    """The arm whose <arm>.json the bundle holds (exactly one)."""
    found = [arm for arm in ARMS if (Path(path) / f"{arm}.json").is_file()]
    if len(found) != 1:
        raise ValueError(f"{path}: expected exactly one of {[a + '.json' for a in ARMS]}, found {found}")
    return found[0]


def _check_sums(path: Path, required) -> None:
    listed = {}
    for line in (path / SUMS).read_text().splitlines():
        digest, _, rel = line.partition("  ")
        if not rel or rel.startswith("/") or ".." in Path(rel).parts:
            raise ValueError(f"{SUMS}: bad line {line!r}")
        listed[rel] = digest
    missing = [r for r in required if r not in listed]
    if missing:
        raise ValueError(f"{SUMS} does not list {missing}")
    for rel, digest in listed.items():
        if not (path / rel).is_file() or file_hash(path / rel) != digest:
            raise ValueError(f"bundle checksum mismatch: {rel}")


def verify_bundle(path, ids) -> dict:
    """Checksums, cache stamps vs `ids` and the adapter checkpoint; return <arm>.json. No side effects."""
    path = Path(path)
    arm = bundle_arm(path)
    if not (path / _train_matrix_files(ids)[1]).is_file():
        raise ValueError("bundle has no train-matrix cache for these catalog ids (ids_sha256 mismatch)")
    cfg = json.loads((path / f"{arm}.json").read_text())
    _check_sums(path, [*bundle_files(ids, cfg, arm), f"{arm}.json"])   # <arm>.json itself is listed, so verified
    if cfg.get("method") != ARMS[arm].method_path:
        raise ValueError(f"{arm}.json method {cfg.get('method')!r} is not {ARMS[arm].method_path!r}")
    ids_hash = _ids_sha(ids)
    stamp = json.loads((path / _train_matrix_files(ids)[1]).read_text())
    if stamp.get("ids_sha256") != ids_hash:
        raise ValueError("train-matrix stamp ids_sha256 does not match the catalog ids")
    if json.loads((path / "cache" / "occurrences-train.json").read_text()).get("ids_sha256") != ids_hash:
        raise ValueError("occurrences stamp ids_sha256 does not match the catalog ids")
    meta = json.loads((path / checkpoint_of(cfg) / "meta.json").read_text())
    ck = meta["train_matrix_stamp"]
    if any(ck.get(k) != stamp.get(k) for k in STAMP_KEYS):
        raise ValueError("adapter train_matrix_stamp differs from the bundle's train-matrix stamp")
    if ck.get("n_ids", len(ids)) != len(ids):   # legacy checkpoints lack n_ids; ids_sha256 already matched
        raise ValueError(f"adapter n_ids {ck['n_ids']} != catalog size {len(ids)}")
    if meta["config"].get("clap_revision") != cfg["clap_revision"]:
        raise ValueError(f"adapter CLAP revision differs from {arm}.json clap_revision")
    return cfg


def load_bundle(path, ids) -> dict:
    """Verify the bundle, then serve data from it: sets os.environ["MLIP_DATA"] to the bundle
    (process-global: every later `data_path` call reads the bundle) and, for arms that need it,
    preloads the train matrix."""
    path = Path(path).resolve()
    cfg = verify_bundle(path, ids)
    os.environ["MLIP_DATA"] = str(path)
    if ARMS[bundle_arm(path)].train_matrix:
        preload_train_cache(list(ids), data=path)
    return cfg


# --- per-request logic (shared with stack_parity) ------------------------------------------

def run_method(arm: str, ex: Example, store, ctx, base_cfg: dict) -> tuple[list[int], dict]:
    """(ranked catalog rows, branch counts) of the arm's method on one Example; its `<arm>-branches`
    print is captured (redirect_stdout is process-wide, so the serving caller holds a lock around this)."""
    buf = io.StringIO()
    with redirect_stdout(buf):
        out = ARMS[arm].method([ex], store, request_cfg(arm, base_cfg, ex), ctx)
    branches = {}
    for line in buf.getvalue().splitlines():
        if line.startswith(f"{arm}-branches "):
            branches = ast.literal_eval(line.split(" ", 1)[1])
    return [int(r) for r in out[ex.example_id]], branches


def build_example(catalog, prompt, seeds) -> Example:
    """Serving Example: matched seed rows in input order, every seed's recording key and video id."""
    cov = catalog.coverage(seeds)
    seed_ids = tuple(cov[s["video_id"]]["catalog_id"] for s in seeds if cov[s["video_id"]]["catalog_id"])
    keys = tuple(cov[s["video_id"]]["recording_key"] for s in seeds)
    meta = {"n_seeds": len(seeds), "seed_video_ids": [s["video_id"] for s in seeds]}
    return Example("serve", "", prompt or None, seed_ids, keys, frozenset(), meta)


def http_encoder(encoder_url: str):
    """encode_text that POSTs each text to the encoder service; (N, D) normalised float32."""
    def encode(texts):
        out = []
        for text in texts:
            try:
                response = requests.post(encoder_url + "/embed", json={"text": text}, timeout=30)
                response.raise_for_status()
                out.append(np.asarray(response.json()["vector"], dtype="float32"))
            except (requests.RequestException, KeyError, ValueError) as error:
                raise EncoderUnavailable(type(error).__name__) from None
        out = np.stack(out)
        return out / np.maximum(np.linalg.norm(out, axis=1, keepdims=True), 1e-12)
    return encode


def http_encoder_revision(encoder_url: str):
    """Callable returning the CLAP revision the encoder service reports on /health (None if absent)."""
    def revision():
        try:
            response = requests.get(encoder_url + "/health", timeout=5)
            response.raise_for_status()
            return response.json().get("revision")
        except (requests.RequestException, ValueError, AttributeError) as error:
            raise EncoderUnavailable(type(error).__name__) from None
    return revision


class BundleRecommender:
    """The bundle arm's method over the worker's catalog; one request at a time (method caches are
    module-global)."""

    def __init__(self, catalog, bundle_path, encode_text, encoder_revision=None):
        """`encoder_revision` (optional callable) returns the text encoder's CLAP revision, checked at warm-up."""
        self.catalog = catalog
        self.encoder_revision = encoder_revision
        self.arm = bundle_arm(bundle_path)
        ids = list(catalog.index.ids)
        self.cfg = load_bundle(bundle_path, ids)
        index = catalog.index.index
        vectors = index.reconstruct_n(0, index.ntotal).astype("float32")
        self.store = store_from_parts(ids, vectors, catalog.lookup,
                                      load_occurrences_cache(ids, data=Path(bundle_path).resolve()))
        self.ctx = RunContext(self.store, encode_text=encode_text, direct_seeds=catalog.direct_seeds)
        self.ctx._ranker = NumpyExactIndex(self.store.vectors)   # never make_ranker: it imports torch
        self.lock = threading.Lock()                 # serialises requests (module-global method caches)
        self._count_lock = threading.Lock()          # guards `branches`, read by /health mid-request
        self._branches = Counter()
        self.ready = False
        adapter.load_checkpoint(checkpoint_of(self.cfg), self.store)   # needs no encoder: fail startup

    @property
    def branches(self) -> dict:
        """Served-request counts per method branch, for /health."""
        with self._count_lock:
            return dict(self._branches)

    def run(self, ex: Example) -> list[int]:
        with self.lock:
            rows, branches = run_method(self.arm, ex, self.store, self.ctx, self.cfg)
        with self._count_lock:
            self._branches.update(branches)
        return rows

    def warm(self) -> None:
        """Check the encoder's CLAP revision, then build the lazy caches (adapter, title TF-IDF, cooc)
        with one prompt and one seeds call."""
        if self.encoder_revision is not None and self.encoder_revision() != self.cfg["clap_revision"]:
            raise ValueError(f"text encoder CLAP revision differs from {self.arm}.json clap_revision")
        n = min(5, len(self.store.ids))
        self.run(Example("serve", "", WARM_PROMPT, (), (), frozenset(), {"n_seeds": 0}))
        self.run(Example("serve", "", None, tuple(self.store.ids[:n]), tuple(self.store.keys[:n]),
                         frozenset(), {"n_seeds": n}))
        self.ready = True

    def recommend(self, prompt, seeds, exclusions, output_k=15) -> list[dict]:
        """Up to `output_k` tracks shaped like `Catalog.shortlist`, never a seed or excluded key."""
        ex = build_example(self.catalog, prompt, seeds)
        ids = [self.store.ids[r] for r in self.run(ex)]
        if not ids:
            return []
        with closing(readonly(self.catalog.lookup)) as db:
            marks = ",".join("?" for _ in ids)
            meta = {row["id"]: row for row in db.execute(
                f"SELECT id, title, artist, duration, isrc FROM tracks WHERE id IN ({marks})", ids)}
        excluded, tracks = set(exclusions) | set(ex.seed_keys), []
        for song_id in ids:
            row = meta[song_id]
            key = "isrc:" + row["isrc"] if row["isrc"] else "mpd:" + song_id
            if key in excluded or not row["title"] or not row["artist"]:
                continue
            tracks.append({"title": row["title"], "artist": row["artist"], "duration_seconds": row["duration"],
                           "recording_key": key})
            excluded.add(key)
            if len(tracks) == output_k:
                break
        return tracks


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    export = sub.add_parser("export", help="write an arm bundle from the data root ($MLIP_DATA)")
    export.add_argument("--out", type=Path, required=True)
    export.add_argument("--arm", choices=sorted(ARMS), default="stack")
    export.add_argument("--config", type=Path, help="method options (default: the arm's ArmSpec.config)")
    args = parser.parse_args()
    print(export_bundle(args.out, arm=args.arm, config=args.config))


if __name__ == "__main__":
    main()
