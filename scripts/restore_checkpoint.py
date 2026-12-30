"""Merge the laptop's model-call caches into this machine's caches.

    python scripts/restore_checkpoint.py

``handoff/`` holds gzipped copies of ``artifacts/cache/*.sqlite`` taken when
the laptop runs stopped. Every run replays a cached call instead of asking the
model again, so after this merge the stopped runs resume where the laptop left
off: E2 at chapter 14, FactConsolidation after the five splits already scored.

Rows already in the local cache are kept (INSERT OR IGNORE), so running this
twice, or after local runs have started, loses nothing.
"""

from __future__ import annotations

import gzip
import shutil
import sqlite3
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SOURCE = ROOT / "handoff"
TARGET = ROOT / "artifacts" / "cache"
SCHEMA = ("CREATE TABLE IF NOT EXISTS gen ("
          " key TEXT PRIMARY KEY, model TEXT, prompt TEXT, output TEXT, meta TEXT)")


def merge(packed: Path, target: Path) -> tuple[int, int]:
    """Copy the rows of one gzipped cache into ``target``; return (added, total)."""
    target.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        plain = Path(tmp) / packed.stem
        with gzip.open(packed, "rb") as src, plain.open("wb") as dst:
            shutil.copyfileobj(src, dst)
        conn = sqlite3.connect(target)
        try:
            conn.execute(SCHEMA)
            before = conn.execute("SELECT COUNT(*) FROM gen").fetchone()[0]
            conn.execute("ATTACH DATABASE ? AS cp", (str(plain),))
            conn.execute("INSERT OR IGNORE INTO gen SELECT key, model, prompt, output, meta"
                         " FROM cp.gen")
            conn.commit()
            conn.execute("DETACH DATABASE cp")
            after = conn.execute("SELECT COUNT(*) FROM gen").fetchone()[0]
        finally:
            conn.close()
    return after - before, after


def main() -> int:
    packs = sorted(SOURCE.glob("*.sqlite.gz"))
    if not packs:
        print(f"no checkpoints in {SOURCE}", file=sys.stderr)
        return 1
    for packed in packs:
        target = TARGET / packed.stem
        added, total = merge(packed, target)
        print(f"{target.relative_to(ROOT)}: {added} calls added, {total} in all")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
