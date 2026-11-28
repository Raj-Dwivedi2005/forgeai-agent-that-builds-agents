"""Safe CSV lookup tool for structured tables inside an agent's doc folder."""

from __future__ import annotations

import csv
import io
import re
from pathlib import Path
from typing import Any


def _read_csv_rows(path: Path) -> list[dict[str, str]]:
    raw = path.read_bytes()
    text = raw.decode("utf-8-sig", errors="replace")
    reader = csv.DictReader(io.StringIO(text))
    return [{(k or "").strip(): (v or "").strip() for k, v in row.items()} for row in reader]


def run_csv_lookup(query: str, doc_dir: Path, limit: int = 8) -> dict[str, Any]:
    """Search all CSV files under doc_dir for rows matching query tokens."""
    if not doc_dir.exists():
        return {"tool": "csv_lookup", "ok": False, "error": f"Missing doc_dir: {doc_dir}"}

    csv_files = sorted(doc_dir.rglob("*.csv"))
    if not csv_files:
        return {"tool": "csv_lookup", "ok": False, "error": "No CSV files found in doc_dir."}

    tokens = [
        t
        for t in re.findall(r"[a-z0-9\-_.]+", query.lower())
        if len(t) > 1 and t not in {"the", "for", "and", "what", "with", "from", "price", "part"}
    ]
    matches: list[tuple[int, str, dict[str, str]]] = []
    for csv_path in csv_files:
        rel = csv_path.relative_to(doc_dir).as_posix()
        try:
            rows = _read_csv_rows(csv_path)
        except Exception:
            continue
        for row in rows:
            blob = " ".join(f"{k} {v}".lower() for k, v in row.items())
            score = 1 if not tokens else sum(1 for tok in tokens if tok in blob)
            if score > 0:
                matches.append((score, rel, row))

    matches.sort(key=lambda item: (-item[0], item[1]))
    top = [{"file": f, "row": r} for _, f, r in matches[:limit]]
    return {
        "tool": "csv_lookup",
        "ok": True,
        "query": query,
        "match_count": len(top),
        "matches": top,
    }
