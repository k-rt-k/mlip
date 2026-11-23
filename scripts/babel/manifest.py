"""Write MANIFEST.json ([{path, bytes, sha256}], sorted) for a data root.

Usage: python scripts/babel/manifest.py DIR
Skips run outputs and growing files, whose changes would alter the hash recorded in run provenance:
autoresearch/, previews/, cache/ (cache files carry their own sha256 stamps), reports/ (teammate
outputs), temporal/ (study logs and caches), gpu/ (lock slots) and *.log files.
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from autoresearch.provenance import file_hash  # noqa: E402

SKIP = {"autoresearch", "previews", "cache", "reports", "temporal", "gpu"}


def build(root: Path) -> list[dict]:
    rows = []
    for p in root.rglob("*"):
        rel = p.relative_to(root)
        if (p.is_file() and rel.parts[0] not in SKIP and rel.name != "MANIFEST.json"
                and p.suffix != ".log"):
            rows.append({"path": rel.as_posix(), "bytes": p.stat().st_size, "sha256": file_hash(p)})
    return sorted(rows, key=lambda r: r["path"])


if __name__ == "__main__":
    root = Path(sys.argv[1])
    (root / "MANIFEST.json").write_text(json.dumps(build(root), indent=1))
