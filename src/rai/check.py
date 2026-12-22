"""Verify every cited quotation in the project's reports and source cards."""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

from .config import Project
from .io_utils import read_json
from .store import Store, is_metadata_only
from .verify import verify_quote

NOTE_QUOTE = re.compile(
    r"[\"\u201c]([^\"\u201d]{12,}?)[\"\u201d][.,;:]?\s*\[@([\w:.\-]+)"
    r"(?:,\s*([^;\]]+))?(?:;[^\]]*)?\]"
)


@dataclass
class QuoteCheck:
    file: str
    cite_key: str
    location: str
    quote: str
    status: str
    detail: str = ""


def _check(store: Store, file: str, key: str, loc: str, quote: str) -> QuoteCheck:
    source = store.source(key)
    if source is not None and is_metadata_only(source):
        return QuoteCheck(file, key, loc, quote, "cannot check", "held without text")
    result = verify_quote(store, key, quote, loc or None)
    detail = ""
    if result["status"] in {"near", "elsewhere"}:
        wording = result.get("actual_wording") or ""
        detail = f"source has: {wording} at {result.get('location')}"
    elif result.get("error"):
        detail = result["error"]
    return QuoteCheck(file, key, loc, quote, result["status"], detail)


def check_card_quotes(project: Project, store: Store) -> list[QuoteCheck]:
    """Verify quotations directly from canonical source-card JSON records."""
    results: list[QuoteCheck] = []
    for card_file in sorted(project.cards_dir.glob("*.json")):
        if card_file.name.endswith(".prev.json"):
            continue
        data = read_json(card_file)
        cite_key = str(data.get("cite_key") or card_file.stem)
        inner = data.get("card")
        if not isinstance(inner, dict):
            continue
        for passage in inner.get("passages", []):
            quote = str(passage.get("quote") or "").strip()
            if not quote:
                continue
            loc = str(passage.get("location") or "")
            results.append(_check(store, project.rel(card_file), cite_key, loc, quote))
    return results


def check_quotes(project: Project, paths: list[Path] | None = None) -> list[QuoteCheck]:
    store = Store(project)
    results: list[QuoteCheck] = []
    try:
        files = paths or sorted(project.reports_dir.rglob("*.md"))
        for path in files:
            text = path.read_text(encoding="utf-8")
            for m in NOTE_QUOTE.finditer(text):
                results.append(
                    _check(
                        store,
                        project.rel(path),
                        m.group(2),
                        m.group(3) or "",
                        m.group(1),
                    )
                )
        if paths is None:
            results += check_card_quotes(project, store)
    finally:
        store.close()
    return results
