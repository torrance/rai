"""Source pairings already evidenced in the project, without a model call.

A pairing is two library sources that the writer's draft, working notes or a
report already put together. The view is a survey of existing connections, not
a claim that they are new; it is meant to make the pairings that the project has
already made available where the next question is framed.
"""

from __future__ import annotations

import re
from collections import OrderedDict
from dataclasses import dataclass, field
from itertools import combinations

from .config import Project
from .memory import CommitmentsStore, KnowledgeStore
from .store import Store

# Mirror the draft parser: a key ends in a word character, and an @ inside an
# email or handle is not a citation.
CITE_KEY = re.compile(r"(?<![\w.])@([\w:.#$%&\-+?<>~/]+\w)")
BIB_HEADING = re.compile(
    r"^(#{1,6})\s*(?:sources?\s+(?:read|cited)|references?|bibliography|"
    r"works cited)\s*$",
    re.IGNORECASE,
)
INLINE_BIB = re.compile(
    r"^\s*(?:#{1,6}\s*|[-*+>]\s*)?(?:sources?\s+(?:read|cited)|references?|"
    r"bibliography|works cited)\b",
    re.IGNORECASE,
)
HEADING = re.compile(r"^(#{1,6})\s+")
MAX_CONTEXTS = 3
DEFAULT_LIMIT = 12
MAX_LIMIT = 50


@dataclass
class Pairing:
    a: str
    b: str
    count: int = 0
    contexts: list[str] = field(default_factory=list)

    def add(self, context: str) -> None:
        self.count += 1
        if context not in self.contexts and len(self.contexts) < MAX_CONTEXTS:
            self.contexts.append(context)


def resolve_limit(limit: int) -> int:
    """A usable result limit: zero or negative means the default."""
    if limit <= 0:
        return DEFAULT_LIMIT
    return min(int(limit), MAX_LIMIT)


def _add(
    pairs: OrderedDict[tuple[str, str], Pairing],
    a: str,
    b: str,
    context: str,
    known: set[str],
) -> None:
    if a == b or a not in known or b not in known:
        return
    if b < a:
        a, b = b, a
    key = (a, b)
    if key not in pairs:
        pairs[key] = Pairing(a, b)
    pairs[key].add(context)


def _keys(value: str, known: set[str]) -> list[str]:
    return sorted({key for key in CITE_KEY.findall(value or "") if key in known})


def _without_bibliography(text: str) -> str:
    """Drop sections headed Sources read / References / Bibliography."""
    out: list[str] = []
    skip_level: int | None = None
    for line in text.splitlines():
        stripped = line.strip()
        match = BIB_HEADING.match(stripped)
        if match:
            skip_level = len(match.group(1))
            continue
        if skip_level is not None:
            heading = HEADING.match(stripped)
            if heading and len(heading.group(1)) <= skip_level:
                skip_level = None
            else:
                continue
        out.append(line)
    return "\n".join(out)


def build_pairings(project: Project) -> list[Pairing]:
    """All evidenced pairs, most frequent first. Never creates the index."""
    if not project.db_path.exists():
        return []
    store = Store(project)
    try:
        known = {row["cite_key"] for row in store.sources()}
        if not known:
            return []
        pairs: OrderedDict[tuple[str, str], Pairing] = OrderedDict()

        ks = KnowledgeStore(project)
        for node in ks.list_nodes(lifecycle="active", store=store):
            keys = set(node.sources)
            keys.update(cit.cite_key for cit in node.citations if cit.cite_key)
            cited = sorted(key for key in keys if key in known)
            context = f"note {node.id}: {node.title}"
            for a, b in combinations(cited, 2):
                _add(pairs, a, b, context, known)

        seen_claim_groups: dict[tuple[str, int, str], str] = {}
        for row in CommitmentsStore(project).claims_for():
            cited_val = row.get("cited") or ""
            if not cited_val:
                continue
            group_key = (str(row["chapter"]), int(row["para"]), cited_val)
            seen_claim_groups.setdefault(group_key, str(row.get("claim") or ""))
        for (chapter, para, cited_val), claim_text in seen_claim_groups.items():
            keys = _keys(cited_val, known)
            if len(keys) < 2:
                continue
            claim = " ".join(claim_text.split())[:120]
            context = f"{chapter} para {para}: {claim}"
            for a, b in combinations(keys, 2):
                _add(pairs, a, b, context, known)

        for path in sorted(project.reports_dir.rglob("*.md")):
            if path.name == "reading-list.md":  # generated, not a research report
                continue
            text = _without_bibliography(path.read_text(encoding="utf-8"))
            for block in re.split(r"\n\s*\n", text):
                if INLINE_BIB.match(block.lstrip()):
                    continue
                keys = _keys(block, known)
                if len(keys) < 2:
                    continue
                first = " ".join(block.split())[:120]
                context = f"{project.rel(path)}: {first}"
                for a, b in combinations(keys, 2):
                    _add(pairs, a, b, context, known)
    finally:
        store.close()

    return sorted(pairs.values(), key=lambda pair: (-pair.count, pair.a, pair.b))


def pairings(project: Project, limit: int = DEFAULT_LIMIT) -> list[Pairing]:
    """The top ``limit`` evidenced pairs, most frequent first."""
    return build_pairings(project)[: resolve_limit(limit)]
