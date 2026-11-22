"""scripts/babel/manifest.py: harness inputs only; run outputs, caches and logs are skipped."""
import importlib.util
from pathlib import Path

spec = importlib.util.spec_from_file_location(
    "manifest", Path(__file__).resolve().parents[2] / "scripts" / "babel" / "manifest.py")
manifest = importlib.util.module_from_spec(spec)
spec.loader.exec_module(manifest)


def test_skips_outputs_caches_and_logs(tmp_path):
    for rel in ("splits/v1/mpd-dev.jsonl", "eras/eras.json", "autoresearch/runs/x.json", "previews/a.mp3",
                "cache/c.npy", "reports/r.txt", "temporal/rank.npz", "gpu/slot.lock", "eras-run.log",
                "MANIFEST.json"):
        (tmp_path / rel).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / rel).write_text("x")
    assert [r["path"] for r in manifest.build(tmp_path)] == ["eras/eras.json", "splits/v1/mpd-dev.jsonl"]
