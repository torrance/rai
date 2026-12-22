"""The rai MCP server, started by OpenCode over stdio from the project folder."""

from __future__ import annotations

import functools
import json
import logging
import re
from pathlib import Path
from typing import Any

try:  # mcp >= 2 renamed FastMCP to MCPServer; the decorator API is the same.
    from mcp.server.mcpserver import MCPServer as FastMCP
except ImportError:  # pragma: no cover - mcp 1.x
    from mcp.server.fastmcp import FastMCP

from . import candidates as cand
from . import notes as notes_view
from .cards import build_card, has_card, no_card_message
from .cards import read_card as _read_card
from .config import Project, load_project
from .deep_read import deep_read as _deep_read
from .llm import LLMError
from .logs import setup_logging
from .memory import CommitmentsStore, normalise_scope
from .output import (
    AGENT_MAX_BYTES,
    AGENT_MAX_TOKENS,
    MAX_TOOL_OUTPUT_BYTES,
    clip_tool_text,
    next_call,
    page_text,
    slice_page,
    tool_result_bytes,
)
from .provenance import (
    EpistemicStatus,
    Origin,
    Provenance,
    ToolResult,
    VoiceOwner,
    agent_memory_provenance,
    candidate_provenance,
    digest_provenance,
    history_provenance,
    pipeline_summary_provenance,
    primary_excerpt_provenance,
    writer_prose_provenance,
    writer_record_provenance,
)
from .search import is_toc, search_with_status
from .search import read_location as _read_location
from .store import (
    Store,
    is_metadata_only,
    read_unavailable_message,
)
from .usage import log_tool_call
from .verify import verify_quote as _verify_quote

INSTRUCTIONS = """\
rai gives you this project's library, the writer's records, and the full history of
earlier conversations. Structured results carry provenance: origin, epistemic_status
and voice.
- rai pages large read results (about 20 KB per page) and gives an exact `next`
  call. Results are resent on every later call, so keep reads narrow and
  follow `next` only if you need it.
- Maps point, sources prove. Cards, maps, digests and summaries are a model's
  reading or summary, not the writer's own map or knowledge. They are
  orientation only.
  read_location, verify_quote and verified deep_read passages are the sources' words.
- search_passages searches the library's text. The Zotero tools find metadata or
  known items.
- For broad questions over long works or long external candidates (C*, DOI, URL),
  call deep_read.
- trace_citations follows citation links from a cite key, C*, DOI or OpenAlex ID.
- Earlier conversations: list_sessions, search_history, read_history. Check them
  when a new topic starts or a topic branches. Every turn says who said it and
  when. What was said then may have been wrong, or may no longer hold: it is
  context and leads, never a ruling. Session digests are a model's index: read
  the turns before relying on them. The current conversation is not in the
  history yet.
- Record writer dispositions immediately, in their words (resolve_objection,
  record_decision, revoke_decision, set_reading_status, save_candidate,
  save_candidates, decide_candidate, judge_library_match), and confirm in one line.
  Reading status belongs to the writer only.
"""

# read_history, agent view: a turn in a multi-turn range is a preview; read one
# turn alone (from_turn == to_turn) for its exact text, paged by char_offset.
HISTORY_PREVIEW_BYTES = 3_000
HISTORY_PREVIEW_BYTES_WRITER = 8_000  # the writer's own words get more room
HISTORY_TOOL_FIELD_BYTES = 4_000  # per stored tool args/result/error

log = logging.getLogger("rai.server")


def _wrap_result(
    provenance: Any,
    data: Any,
    warnings: list[str] | None = None,
) -> dict[str, Any]:
    result = ToolResult(
        provenance=provenance,
        data=data,
        warnings=list(warnings or []),
    )
    size = tool_result_bytes(result)
    if size > MAX_TOOL_OUTPUT_BYTES:
        message = (
            f"The result was {size} bytes, above the "
            f"{MAX_TOOL_OUTPUT_BYTES}-byte tool budget; ask for a narrower range."
        )
        log.warning("Tool result exceeded its budget: %s", message)
        result = ToolResult(
            provenance=provenance,
            data=data,
            warnings=[*(warnings or []), message],
        )
    return result.model_dump(mode="json")


def _turn_number(ref: str) -> int | None:
    match = re.search(r"\bT(\d+)\b", ref)
    return int(match.group(1)) if match else None


def _preview_turn(turn: dict[str, Any], session: str) -> None:
    text = str(turn.get("text") or "")
    limit = (
        HISTORY_PREVIEW_BYTES_WRITER
        if turn.get("speaker") == "writer"
        else HISTORY_PREVIEW_BYTES
    )
    page, next_offset = slice_page(text, 0, limit)
    if next_offset >= len(text):
        return
    n = _turn_number(str(turn.get("ref") or ""))
    alone = "read this turn alone with from_turn equal to to_turn"
    where = (
        next_call(
            "read_history",
            session=session,
            from_turn=n,
            to_turn=n,
            fallback=alone,
        )
        if n is not None
        else alone
    )
    turn["text"] = (
        f"{page}\n[clipped: {len(text) - len(page)} more characters; "
        f"read this turn alone: {where}]"
    )
    turn["text_truncated"] = True
    turn["text_chars"] = len(text)


def _page_single_turn(
    result: dict[str, Any],
    turn: dict[str, Any],
    session: str,
    char_offset: int,
    include_tool_output: bool,
) -> None:
    full = str(turn.get("text") or "")
    others = {k: v for k, v in turn.items() if k != "text"}
    budget = max(
        1_000,
        AGENT_MAX_BYTES - 4_000 - len(json.dumps(others, ensure_ascii=False).encode()),
    )
    page, next_offset = slice_page(full, char_offset, budget)
    for _ in range(4):
        # JSON escapes (\n, quotes, control characters) enlarge the encoded
        # page; shrink the raw size by the measured inflation ratio.
        escaped = len(json.dumps(page, ensure_ascii=False).encode()) - 2
        if escaped <= budget or len(page) <= 1:
            break
        raw_budget = max(1, int(len(page.encode()) * budget / escaped * 0.95))
        page, next_offset = slice_page(full, char_offset, raw_budget)
    turn["text"] = page
    if char_offset > 0:
        turn["text_start"] = min(char_offset, len(full))
    if next_offset < len(full):
        n = _turn_number(str(turn.get("ref") or ""))
        turn["text_truncated"] = True
        turn["text_chars"] = len(full)
        result["next_char_offset"] = next_offset
        result["next"] = next_call(
            "read_history",
            session=session,
            from_turn=n,
            to_turn=n,
            include_tool_output=include_tool_output or None,
            char_offset=next_offset,
            fallback=f"repeat your call with char_offset={next_offset}",
        )


def _shape_history_turns(
    result: dict[str, Any],
    session: str,
    *,
    single: bool,
    char_offset: int,
    include_tool_output: bool,
) -> None:
    """Agent-only: bound each turn so that no page can come back empty."""
    turns = result.get("turns") or []
    for turn in turns:
        tool = turn.get("tool")
        if not isinstance(tool, dict):
            continue
        for key in ("args", "result", "error"):
            value = tool.get(key)
            if isinstance(value, str):
                clipped, omitted = clip_tool_text(
                    value,
                    limit_bytes=HISTORY_TOOL_FIELD_BYTES,
                    hint="Tool output clipped.",
                )
                if omitted:
                    tool[key] = clipped
                    tool["tool_output_truncated"] = True
    if single and len(turns) == 1:
        _page_single_turn(result, turns[0], session, char_offset, include_tool_output)
    else:
        for turn in turns:
            _preview_turn(turn, session)


def _bounded_json_result(
    result: dict[str, Any],
    list_keys: tuple[str, ...],
    hint: str,
    *,
    provenance: Provenance | None = None,
) -> tuple[dict[str, Any], list[str]]:
    """Trim JSON lists until the serialized result fits the tool budget."""

    def size(value: dict[str, Any]) -> int:
        if provenance is not None:
            return tool_result_bytes(
                ToolResult(provenance=provenance, data=value, warnings=[hint])
            )
        return len(json.dumps(value, ensure_ascii=False).encode("utf-8"))

    # Leave room for the warnings that the wrapper adds after trimming.
    budget = AGENT_MAX_BYTES - 500
    if size(result) <= budget:
        return result, []
    first_turn_number: int | None = None
    if "turns" in list_keys:
        turns = result.get("turns") or []
        if turns:
            first_turn_number = _turn_number(str(turns[0].get("ref") or ""))
    for key in list_keys:
        items = list(result.get(key) or [])
        while items and size({**result, key: items}) > budget:
            items.pop()
        result[key] = items
    result["truncated"] = True
    result["next"] = hint
    while size(result) > budget:
        trimmed = False
        for key in list_keys:
            items = result.get(key) or []
            if items:
                items.pop()
                result[key] = items
                trimmed = True
                break
        if not trimmed:
            break
    if "turns" in list_keys:
        turns = result.get("turns") or []
        if turns:
            last_shown = _turn_number(str(turns[-1].get("ref") or ""))
            if last_shown is not None:
                result["next_from_turn"] = last_shown + 1
        elif first_turn_number is not None:
            result["next_from_turn"] = first_turn_number
    return result, [f"Result truncated. {hint}"]


def _source_role(src: Any) -> str:
    try:
        return str(src["role"] or "")
    except (KeyError, IndexError, TypeError):
        return ""


def _recorded(result: Any) -> bool:
    """Whether a recording tool's result says something was actually recorded."""
    if isinstance(result, list):
        return bool(result)
    if not isinstance(result, dict):
        return False
    if "saved" in result:  # save_candidates: counts, one of which is "error"
        return bool(result["saved"])
    return not result.get("error") and result.get("ok") is not False


def _after_record(project: Project) -> None:
    """Rebuild the live briefing after anything is recorded.

    Updates `.rai/brief.md` (for `read_notes("brief")` and the next `rai open`)
    without touching `.rai/brief-frozen.md` (apart from first-run seeding when it
    does not yet exist), so active OpenCode sessions keep their prompt cache
    warm. A rebuild failure never fails the tool.
    """
    try:
        from .brief import build_brief

        build_brief(project)
    except Exception:  # noqa: BLE001
        logging.getLogger("rai.server").exception("could not rebuild the briefing")


def make_server(project: Project) -> FastMCP:
    mcp = FastMCP("rai", instructions=INSTRUCTIONS)
    _register = mcp.tool

    def logged_tool(*targs: Any, **tkwargs: Any):
        """mcp.tool(), but each call leaves a line in .rai/logs/tools.jsonl."""
        register = _register(*targs, **tkwargs)

        def decorate(fn):
            @functools.wraps(fn)
            def wrapper(*args: Any, **kwargs: Any):
                what = ""
                if fn.__name__ == "read_notes":
                    what = str(kwargs.get("what", args[0] if args else ""))
                log_tool_call(project, fn.__name__, what)
                return fn(*args, **kwargs)

            return register(wrapper)

        return decorate

    mcp.tool = logged_tool  # type: ignore[method-assign]

    def store() -> Store:
        return Store(project)

    def commitments() -> CommitmentsStore:
        return CommitmentsStore(project)

    @mcp.tool()
    def search_passages(
        query: str,
        kind: str = "text",
        limit: int = 8,
        sources: list[str] | None = None,
        per_source_limit: int = 0,
        offset: int = 0,
    ) -> dict[str, Any]:
        """Semantic + keyword search over the project's ingested library.

        This is the passage search for the writer's sources: everything rai has
        ingested (the project's Zotero scope and sources-local/), not just
        Zotero metadata. The Zotero tools find items or read one known item;
        they do not provide a library passage search.

        kind="text" (default) searches passages; kind="card" searches source
        cards, which is the quick way to find which sources are about a topic.
        `limit` at most 10; `offset` pages the ranked results; fewer hits than
        `limit` means the ranked results are exhausted. sources restricts the
        search to those cite keys or numeric source ids (omit for the whole
        library); an unknown key returns an error inside data. per_source_limit
        caps hits per source (0 = no cap); use 2 for a library-wide sweep so
        one long book does not fill the results.

        Snippets are cut to about 150 words; call read_location or deep_read
        around hits before summarising or quoting. Wrapped in a ToolResult
        envelope with provenance metadata.
        """
        prov = (
            pipeline_summary_provenance(stage="card")
            if kind == "card"
            else primary_excerpt_provenance(verified=False)
        )
        eff_limit = max(1, min(limit, 10))
        eff_offset = max(0, min(offset, 200))
        s = store()
        try:
            hits, degraded, warning = search_with_status(
                s,
                query,
                kind=kind,
                limit=eff_limit,
                sources=sources,
                per_source_limit=per_source_limit,
                offset=eff_offset,
            )
            roles = {
                r["cite_key"]: str(r["role"] or "")
                for r in s.conn.execute("SELECT cite_key, role FROM sources")
            }
            # Whose words each hit holds. One response can mix a book and the
            # writer's own notes, so the label belongs to the hit.
            for hit in hits:
                hit["snippet"] = str(hit.get("snippet") or "")[:2_000]
                if kind != "card":
                    marks = s.conn.execute(
                        "SELECT comment FROM writer_annotations WHERE source_id=? "
                        "AND block_seq BETWEEN ? AND ?",
                        (
                            hit["source_id"],
                            hit["first_block"],
                            hit.get("last_block", hit["first_block"]),
                        ),
                    ).fetchall()
                    if marks:
                        hit["writer_annotated"] = True
                        comments = [m["comment"] for m in marks if m["comment"]]
                        if comments:
                            hit["writer_comments"] = [str(c)[:500] for c in comments][
                                :3
                            ]
                if kind == "card":
                    hit["voice"], hit["origin"] = "pipeline_model", "pipeline_summary"
                elif roles.get(hit.get("cite_key")) == "writer_notes":
                    hit["voice"], hit["origin"] = "writer", "writer_prose"
                else:
                    hit["voice"] = "source_author"
                    hit["origin"] = "primary_source_excerpt"
            if kind != "card" and hits:
                writer_hits = sum(1 for h in hits if h["voice"] == "writer")
                if writer_hits == len(hits):
                    prov = writer_prose_provenance()
                elif writer_hits:
                    prov = Provenance(
                        origin=Origin.HARNESS,
                        epistemic_status=EpistemicStatus.UNVERIFIED,
                        voice=VoiceOwner.SOURCE_AUTHOR,
                        warning="mixed sources; see per-hit voice and origin",
                    )
            warnings = [warning] if warning else []
            if sources:
                named = []
                for ref in sources:
                    src = s.source(ref)
                    if src is None or not is_metadata_only(src):
                        named = []
                        break
                    named.append(str(src["cite_key"] or ref))
                warnings.extend(
                    read_unavailable_message(key) for key in dict.fromkeys(named)
                )
            next_offset = eff_offset + eff_limit
            if len(hits) == eff_limit and next_offset <= 200:
                warnings.append(
                    "More hits may exist: "
                    + next_call(
                        "search_passages",
                        query=query,
                        kind=kind,
                        limit=eff_limit,
                        offset=next_offset,
                        sources=sources or None,
                        per_source_limit=per_source_limit or None,
                        fallback=f"repeat your call with offset={next_offset}",
                    )
                )
            return _wrap_result(prov, hits, warnings=warnings or None)
        except (ValueError, RuntimeError) as exc:
            return _wrap_result(prov, [{"error": str(exc)}], warnings=[str(exc)])
        finally:
            s.close()

    @mcp.tool()
    def read_location(
        source: str, location: str, radius: int = 0, max_tokens: int = 2500
    ) -> dict[str, Any]:
        """Read the exact text at a location in a source.

        source: cite key (or numeric source_id). location: a canonical section
        title such as "Chapter 1", "Chapter 1, paras 12-20", "p. 79",
        "pp. 79-81", "seq:120", or a heading's words. Use location="toc" for
        the source's section outline with locations and paragraph counts.

        Reads are exact by default: radius=0. Pass radius > 0 to add surrounding
        pages or paragraphs; coverage reports the requested location and the
        wider span actually shown. max_tokens defaults to 2500 and is capped at
        4000 for agent reads. Successful location results carry coverage with
        the resolved section, start/end paragraph or page when available,
        total_paras when the shown paragraph span remains within the resolved
        section, truncated, and clamped. A truncated result gives resume_at and
        an exact next call when a next range exists; a clip-consumed block may
        have neither. A clamped or truncated result also appears in warnings. An
        impossible range returns an error naming the section's real bounds,
        never a substitute from search. Wrapped in a ToolResult envelope.
        """
        s = store()
        try:
            src = s.source(source)
            source_key = str(src["key"] or "") if src else None
            if src is not None and is_metadata_only(src):
                err = read_unavailable_message(str(src["cite_key"] or source))
                return _wrap_result(
                    primary_excerpt_provenance(source_key=source_key, verified=False),
                    {"error": err},
                    warnings=[err],
                )
            eff_tokens = (
                AGENT_MAX_TOKENS
                if is_toc(location)
                else max(1, min(max_tokens, AGENT_MAX_TOKENS))
            )
            res = _read_location(
                s, source, location, radius, eff_tokens, max_bytes=AGENT_MAX_BYTES
            )
            err = res.get("error") if isinstance(res, dict) else None
            notice = res.get("notice") if isinstance(res, dict) else None
            warnings = [str(err)] if err else ([str(notice)] if notice else None)
            return _wrap_result(
                writer_prose_provenance()
                if _source_role(src) == "writer_notes"
                else primary_excerpt_provenance(
                    source_key=source_key, verified=err is None
                ),
                res,
                warnings=warnings,
            )
        finally:
            s.close()

    @mcp.tool()
    def verify_quote(source: str, quote: str, location: str = "") -> dict[str, Any]:
        """Check a quotation against the source text.

        Returns a ToolResult envelope whose data contains status: exact | near
        (with actual_wording to use instead) | elsewhere (with right location) |
        not_found (check read_location before concluding absence).
        """
        s = store()
        try:
            src = s.source(source)
            source_key = str(src["key"] or "") if src else None
            if src is not None and is_metadata_only(src):
                err = read_unavailable_message(str(src["cite_key"] or source))
                return _wrap_result(
                    primary_excerpt_provenance(source_key=source_key, verified=False),
                    {"error": err},
                    warnings=[err],
                )
            res = _verify_quote(s, source, quote, location or None)
            verified = res.get("status") in {"exact", "near", "elsewhere"}
            return _wrap_result(
                writer_prose_provenance()
                if _source_role(src) == "writer_notes"
                else primary_excerpt_provenance(
                    source_key=source_key, verified=verified
                ),
                res,
            )
        finally:
            s.close()

    @mcp.tool()
    def deep_read(
        target: str,
        location_or_section: str = "",
        query: str = "",
        question: str = "",
        passage_only: bool = False,
        max_passages: int = 0,
    ) -> dict[str, Any]:
        """Bounded deep reading over a library source OR an external candidate.

        Uses [models].reading to read the relevant section or retrieved hits,
        synthesise targeted findings for ``question``, and verify quotations
        automatically.

        target: library cite_key / numeric source_id, candidate ID (C1, C2...),
        DOI, or URL. location_or_section: optional canonical section title (for
        example "Chapter 1"), paragraph/page range, or candidate heading.
        Explicit locations are read exactly and never silently replaced by
        search. query: optional keyword focus. question: specific analytical
        question to answer from the text. Targeted library reads omit the TOC
        and report structured coverage/read_depth; an impossible explicit
        location returns a bounds error without calling the reading model.

        passage_only: return verified passages, coverage, caveats and further
        reading only; summary/claims/table_of_contents are empty. Use for
        extraction or sweeps. max_passages: 0 = mode default (passage_only 30,
        max 100; synthesis is fixed at 8). For targeted library reads, when
        passages remain `next` gives an exact deep_read call for the next source
        range; candidate and broad unit reads give prose/skipped sections.

        Only passages with verified=True are rai-verified source wording (for
        external candidates, verified only in the inspected excerpt). The
        summary and claims are the reading model's synthesis.
        claims[].location_resolves only says the claimed location exists;
        claims[].evidence is checked against the supplied excerpt, and
        evidence_verified=True means it matches that excerpt verbatim, ignoring
        case and whitespace differences (not library-wide verification). For
        external candidates, evidence_verified=True means that match in the
        inspected excerpt and location_resolves is false because there is no
        library source. To quote claim evidence, confirm it with verify_quote
        or use a verified passage.

        Returns a ToolResult.
        """
        try:
            return _deep_read(
                project,
                target=target,
                location_or_section=location_or_section,
                query=query,
                question=question,
                passage_only=passage_only,
                max_passages=max_passages,
            ).model_dump(mode="json")
        except LLMError as exc:
            return _wrap_result(
                pipeline_summary_provenance(stage="deep_read"),
                {"ok": False, "target": target, "error": str(exc)},
                warnings=[str(exc)],
            )

    @mcp.tool()
    def read_annotations(cite_key: str, limit: int = 50) -> dict[str, Any]:
        """The writer's own Zotero highlights, margin comments and notes on a source.

        This is their reading trail, in their voice: a highlight is the source's
        wording that they chose to mark, and a comment or note is their own words.
        Cite it as "your note on p. 47 says ...", never as the source's. Having
        annotations is evidence of reading but not a reading status: you may ask
        whether to record one, never record it yourself. Returns a ToolResult.
        """
        s = store()
        try:
            src = s.source(cite_key)
            if src is None:
                err = f"No source {cite_key!r} in the library."
                return _wrap_result(
                    writer_record_provenance(), {"error": err}, warnings=[err]
                )
            rows = notes_view.annotation_dicts(s, src["id"])
            data = {
                "cite_key": str(src["cite_key"]),
                "total": len(rows),
                "annotations": rows[: max(1, min(limit, 200))],
            }
            prov = Provenance(
                origin=Origin.WRITER_RECORD,
                epistemic_status=EpistemicStatus.AUTHORITATIVE,
                voice=VoiceOwner.WRITER,
                source_key=str(src["key"] or ""),
                warning=(
                    "The writer's own reading trail. A highlight's text is the "
                    "source's wording; comments and notes are the writer's words."
                ),
            )
            data, bound_warnings = _bounded_json_result(
                data,
                ("annotations",),
                "Ask for a smaller limit.",
                provenance=prov,
            )
            return _wrap_result(
                prov,
                data,
                warnings=bound_warnings or None,
            )
        finally:
            s.close()

    @mcp.tool()
    def read_card(cite_key: str, part: str = "both", char_offset: int = 0) -> str:
        """A source's general card and/or project note. part: general|project|both.

        `char_offset` pages the text; follow the footer's call only if you
        need the rest.
        """
        s = store()
        try:
            source = s.source(cite_key)
        finally:
            s.close()
        if source is not None and not has_card(source):
            return no_card_message(str(source["cite_key"]), source)
        text = _read_card(project, cite_key, part)
        return page_text(
            text,
            char_offset=char_offset,
            limit_bytes=AGENT_MAX_BYTES - 500,
            next_hint=lambda n: next_call(
                "read_card",
                cite_key=cite_key,
                part=part,
                char_offset=n,
                fallback=f"repeat your call with char_offset={n}",
            ),
        )

    @mcp.tool()
    def refresh_card(cite_key: str) -> str:
        """Rebuild one source's card and project note (takes minutes)."""
        s = store()
        try:
            source = s.source(cite_key)
            if source is None:
                return f"No source {cite_key!r}."
            if not has_card(source):
                return no_card_message(cite_key, source)
            try:
                path = build_card(project, s, source, say=log.info)
            except LLMError as exc:
                return f"Could not rebuild card for {cite_key}: {exc}"
            return f"Rebuilt {project.rel(path)}."
        finally:
            s.close()

    @mcp.tool()
    def read_notes(
        what: str,
        file: str = "",
        status: str = "",
        limit: int = 0,
        source: str = "",
        candidate: str = "",
        char_offset: int = 0,
    ) -> str:
        """Read one of the project's internal records.

        what: brief | corpus_map | draft_index (optional file=, a draft path;
        deterministic section index with line/para ranges and opening
        text — use the built-in read tool with offset/limit for targeted reads)
        | objections (optionally file=, and status= open, will_address,
        answered, dismissed or unresolved) | decisions | reading | sources |
        candidates (optionally status= shortlisted, maybe, read, dismissed or
        possible_match, and candidate=C9 for one full record) | annotations
        (source= filters by cite key). limit= caps sources and candidates and
        says how many were left out. `char_offset` pages the text; follow the
        footer's call only if you need the rest.

        corpus_map is written by a model. It is orientation, not the writer's
        words or knowledge. Do not attribute its themes, gaps, coverage or
        categories to the writer.
        """
        text = notes_view.read_notes(
            project, what, file, status, limit, source, candidate
        )
        return page_text(
            text,
            char_offset=char_offset,
            limit_bytes=AGENT_MAX_BYTES - 500,
            next_hint=lambda n: next_call(
                "read_notes",
                what=what,
                file=file or None,
                status=status or None,
                limit=limit or None,
                source=source or None,
                candidate=candidate or None,
                char_offset=n,
                fallback=f"repeat your call with char_offset={n}",
            ),
        )

    @mcp.tool()
    def list_sessions(
        since: str = "", until: str = "", limit: int = 20
    ) -> dict[str, Any]:
        """List earlier sessions, newest first: handle (S14), first and last date, which
        agents took part, number of turns, and the digest's title and one-line summary.
        The title and summary are a model's summary, for finding sessions; "digest":
        "pending" means no digest covers its turns yet. Use this for questions like
        "when did we ..." or "what did we do last week", then read_history to read one.

        since, until: dates as YYYY-MM-DD, inclusive. limit: default 20, at most 50.
        """
        from .history_index import list_sessions as history_list_sessions

        result = history_list_sessions(
            project, since=since, until=until, limit=max(1, min(limit, 50))
        )
        warning = str(result.get("warning") or "")
        result, warnings = _bounded_json_result(
            result,
            ("sessions",),
            "Ask for a smaller limit or a narrower date range.",
            provenance=digest_provenance(),
        )
        if (result.get("total") or 0) > len(result.get("sessions") or []):
            result["truncated"] = True
        return _wrap_result(
            digest_provenance(),
            result,
            warnings=([warning] if warning else []) + warnings,
        )

    @mcp.tool()
    def search_history(
        query: str,
        mode: str = "hybrid",
        speaker: str = "",
        since: str = "",
        until: str = "",
        session: str = "",
        limit: int = 8,
    ) -> dict[str, Any]:
        """Search earlier conversations with the writer. The current conversation is not
        included. Use it when a new topic starts, when a topic branches or turns up a
        new lead, and when the writer refers to the past.

        Returns "hits": turns that match, best first. Each hit gives:
          ref: the session and turn, e.g. "S14 T32"
          date: when it was said
          speaker / said_by: who said it.
            writer = the writer's own words on that date. They may have been wrong
                     then, and the writer may have changed their mind since;
            peer, critic, agent = an AI agent's words (often yours, in an
                     earlier session): suggestions or readings that may be wrong,
                     never evidence;
            tool = what a tool returned at that time.
          matched_by: "words and meaning", "words", or "meaning only". A "meaning only"
                hit may not be about your topic at all: read it before treating it as a
                match.
          text: a clipped snippet. Before you quote or report it, call the read_history
                call given in "read" to see the full turn. For a tool hit, that call
                reads the single tool turn and its stored arguments and result; read
                around it separately if you need the conversation context.
          later_matches: newer turns that also match. If there are any, read them
                before relying on this one: the topic came up again.
        Also returns "sessions": up to 3 session digests that match.
        These are a model's summaries, useful for finding where to look. Never report
        them as what was said. A session with "digest": "pending" has no digest
        covering its latest turns, so it has no current summary.

        mode: "hybrid" (default: meaning and keywords), "exact" (the exact phrase,
          ignoring case: use it for names, titles and quoted words), "semantic"
          (meaning only when embeddings are available; keywords otherwise).
        speaker: "" (default: the writer and the agents, no tool output), "writer",
          "peer", "critic" or "tool".
        since, until: dates as YYYY-MM-DD, inclusive.
        session: one session only, e.g. "S14".
        limit: at most 10 (default 8).
        """
        from .history_index import search_history as history_search

        result = history_search(
            project,
            query,
            mode=mode,
            speaker=speaker,
            since=since,
            until=until,
            session=session,
            limit=max(1, min(limit, 10)),
        )
        result, bound_warnings = _bounded_json_result(
            result,
            ("hits", "sessions"),
            "Ask for a smaller limit or a narrower query.",
            provenance=history_provenance(),
        )
        return _wrap_result(
            history_provenance(),
            result,
            warnings=(result.get("warnings") or []) + bound_warnings or None,
        )

    @mcp.tool()
    def read_history(
        session: str,
        from_turn: int = 0,
        to_turn: int = 0,
        include_tool_output: bool = False,
        char_offset: int = 0,
    ) -> dict[str, Any]:
        """Read turns of one earlier session; writer and agent turns are verbatim,
        and tool turns are bounded records.

        session: e.g. "S14" (from list_sessions or a search hit).
        from_turn, to_turn: inclusive turn numbers; at most 20 turns per call.
        Omit both to get the session's digest (a model's summary), its first 20 turns,
        total_turns and last_turn; to read the end of a session, pass
        from_turn=last_turn-9.
        In a range, a long turn is shown as a preview that ends with a clipped note
        and the exact call to read that turn alone. To read one turn in full, pass
        from_turn equal to to_turn: its text is exact and, if it is longer than one
        page, char_offset (from the result's next call) pages through it.
        If no digest covers the session, digest is null and digest_note gives the
        range for its last turns.
        include_tool_output: false (default) shows a tool turn as one line plus its
        name, caller, status and stored sizes. True adds the stored arguments,
        result and error for that tool turn (each clipped to about 4 KB). To avoid
        multiplying payloads across a range, details are included only when the
        selected turns have one tool turn; with several, all tool turns stay compact
        and the result includes a warning. Read one tool turn at a time when you
        need its payload.

        Each turn gives its ref, date, time, speaker and said_by (see search_history).
        A turn the writer asked rai to forget shows as "[forgotten at the writer's
        request]": do not guess what it said.
        """
        from .history_index import read_history as history_read_history

        single = from_turn > 0 and to_turn == from_turn
        char_offset = max(0, char_offset)
        if char_offset and not single:
            err = "char_offset applies only when from_turn equals to_turn."
            return _wrap_result(
                history_provenance(),
                {"turns": [], "error": err},
                warnings=[err],
            )
        session = session.strip().upper()
        result = history_read_history(
            project,
            session,
            from_turn=from_turn,
            to_turn=to_turn,
            include_tool_output=include_tool_output,
            max_turns=20,
        )
        result["requested_from_turn"] = from_turn
        result["requested_to_turn"] = to_turn
        _shape_history_turns(
            result,
            session,
            single=single,
            char_offset=char_offset,
            include_tool_output=include_tool_output,
        )
        had_turns = bool(result.get("turns"))
        result, bound_warnings = _bounded_json_result(
            result,
            ("turns",),
            "Ask for a narrower range with from_turn/to_turn.",
            provenance=history_provenance(),
        )
        if result.get("truncated") and not result.get("turns") and had_turns:
            # Defensive: every turn is bounded above, so an empty page here
            # means _bounded popped the sole shaped turn. Skip it (warning
            # below) rather than loop on a cursor pointing back at it; this
            # supersedes any char-offset next the shaping set.
            first = int(result.get("next_from_turn") or max(1, from_turn or 1))
            result.pop("next_char_offset", None)
            result["next_from_turn"] = first + 1
            bound_warnings.append(
                f"Turn {first} could not be fitted into the tool budget and was "
                "skipped. Tell the writer if its content matters."
            )
        if "next_char_offset" not in result:
            if result.get("truncated") and not result.get("next_from_turn"):
                result["next_from_turn"] = max(1, from_turn or 1)
            next_from = result.get("next_from_turn")
            if next_from is not None:
                last_turn = int(result.get("last_turn") or next_from)
                result["next"] = next_call(
                    "read_history",
                    session=session,
                    from_turn=int(next_from),
                    to_turn=min(int(next_from) + 19, last_turn),
                    include_tool_output=include_tool_output or None,
                    fallback=f"repeat your call with from_turn={int(next_from)}",
                )
        warnings = [
            str(value)
            for value in (result.get("warning"), result.get("error"))
            if value
        ] + bound_warnings
        return _wrap_result(history_provenance(), result, warnings=warnings or None)

    @mcp.tool()
    def raise_objections(
        file: str, objections: list[dict[str, str]], agent: str = ""
    ) -> dict[str, Any]:
        """Register objections to a draft file and get an id (O1, O2...) for each.

        objections: a list of {"paras": "14-16", "summary": "one sentence"}.
        Present them to the writer with these ids. agent: your own name
        ("critic" or "peer"). Returns a ToolResult.
        """
        rows = commitments().raise_objections(file, objections, agent=agent)
        if _recorded(rows):
            _after_record(project)
        return _wrap_result(
            agent_memory_provenance(
                warning=(
                    "Critic synthesis; requires writer disposition via "
                    "resolve_objection."
                )
            ),
            rows,
        )

    @mcp.tool()
    def resolve_objection(
        objection_id: str,
        status: str,
        note: str = "",
        writer_utterance: str = "",
        agent: str = "",
    ) -> dict[str, Any]:
        """Record what the writer decided about an objection (returns ToolResult).

        status: dismissed (never raise it again), will_address (still open, they
        plan to fix it), answered (they've dealt with it in the draft), or open
        (reopen it). writer_utterance: the writer's exact words. agent: your
        own name ("peer" or "critic").
        """
        res = commitments().resolve_objection(
            objection_id,
            status,
            note,
            writer_utterance=writer_utterance,
            agent=agent,
        )
        if _recorded(res):
            _after_record(project)
        return _wrap_result(writer_record_provenance(), res)

    @mcp.tool()
    def record_decision(
        text: str,
        refs: str = "",
        writer_utterance: str = "",
        agent: str = "",
    ) -> dict[str, Any]:
        """Record something the writer explicitly decided, in their own terms.

        Only call this when the writer said it. text: the decision.
        writer_utterance: the writer's exact words. agent: your own name
        ("peer" or "critic").
        """
        result = commitments().record_decision(
            text, refs, writer_utterance=writer_utterance, agent=agent
        )
        if result.get("ok"):
            _after_record(project)
        return _wrap_result(
            writer_record_provenance(),
            result,
            warnings=list(result.get("warnings") or []),
        )

    @mcp.tool()
    def revoke_decision(
        decision_id: str, writer_utterance: str = "", agent: str = ""
    ) -> dict[str, Any]:
        """Withdraw a recorded decision (D1, D2...) at the writer's request."""
        result = commitments().revoke_decision(
            decision_id, writer_utterance=writer_utterance, agent=agent
        )
        if result.get("ok"):
            _after_record(project)
        return _wrap_result(writer_record_provenance(), result)

    @mcp.tool()
    def set_reading_status(
        work: str,
        status: str,
        note: str = "",
        scope: str = "",
        writer_utterance: str = "",
        agent: str = "",
    ) -> dict[str, Any]:
        """Record how much of a source or listed work the writer has read.

        Reading status belongs to the writer only. Never record your own
        reading here; neither peer nor critic has a reading status.

        work: a library cite key or key, or a listed work's id (C12).
        scope: What was read: empty for the whole work; `recommended` when the
        writer has read the part(s) the reading list recommends (compare their
        words with the work's Recommended line); otherwise the part they read,
        in their words ('ch. 2'). If they've read only some of the recommended
        parts, give those parts, not `recommended`.
        status: not read | skimmed | read | studied. writer_utterance: the
        writer's exact words. agent: your own name ("peer" or "critic").
        """
        work = str(work or "").strip()
        scope = normalise_scope(scope)
        target = cand.reading_target(project, work)
        if target is None:
            err = f"No library source or listed work {work!r}."
            return _wrap_result(
                writer_record_provenance(),
                {"error": err},
                warnings=[err],
            )
        if scope == "recommended" and not target.listed:
            err = (
                "'recommended' is only for a listed work; "
                f"{target.cite_key!r} is not on the reading list."
            )
            return _wrap_result(
                writer_record_provenance(),
                {"error": err},
                warnings=[err],
            )
        res = commitments().set_reading_status(
            target.cite_key,
            status,
            note,
            scope=scope,
            source_key=target.source_key,
            writer_utterance=writer_utterance,
            agent=agent,
        )
        if _recorded(res):
            cand.render_reading_list(project)
            _after_record(project)
        return _wrap_result(writer_record_provenance(source_key=target.source_key), res)

    @mcp.tool()
    def decide_candidate(
        candidate_id: str,
        decision: str,
        note: str = "",
        writer_utterance: str = "",
        agent: str = "",
    ) -> dict[str, Any]:
        """Change the status of a work already on the list (C1, C2...).

        decision: shortlisted | maybe | dismissed. Use `dismissed` only when the
        writer says not to show it again. writer_utterance: the writer's exact
        words. agent: your own name ("peer" or "critic").
        """
        result = commitments().decide_candidate(
            candidate_id,
            decision,
            note,
            writer_utterance=writer_utterance,
            agent=agent,
        )
        if result.get("ok"):
            cand.render_reading_list(project)
            _after_record(project)
        return _wrap_result(writer_record_provenance(), result)

    @mcp.tool()
    def judge_library_match(
        candidate: str,
        source: str,
        same: bool,
        writer_utterance: str,
        agent: str = "",
    ) -> dict[str, Any]:
        """Record the writer's answer to whether a listed work is a library work.

        Call only after the writer has answered: "yes, C2 is the book in my
        library" (same=true), "no, C9 isn't that source" (same=false). Also
        overrides an automatic match the writer says is wrong. candidate: the
        C id; source: a cite key or zotero:/local: key. writer_utterance: the
        writer's exact words. agent: your own name ("peer" or "critic").
        """
        s = store()
        try:
            row = s.source(source)
            if row is None:
                err = f"No source {source!r} in the library."
                return _wrap_result(
                    writer_record_provenance(), {"error": err}, warnings=[err]
                )
            source_key = str(row["key"] or "")
        finally:
            s.close()
        cs = commitments()
        result = cs.judge_library_match(
            candidate,
            source_key,
            "same" if same else "different",
            writer_utterance=writer_utterance,
            agent=agent,
        )
        if _recorded(result):
            cand.render_reading_list(project)
            _after_record(project)
        data = dict(result)
        if result.get("ok"):
            items = cand.with_library_status(project, cs.candidates())
            item = next((i for i in items if i["id"] == result.get("candidate")), None)
            if item is not None:
                data.update(
                    {
                        "status": item["status"],
                        "in_library": item["in_library"],
                        "match_basis": item["match_basis"],
                        "library_title": item["library_title"],
                        "library_authors": item["library_authors"],
                        "library_year": item["library_year"],
                        "reading_status": item["reading_status"],
                        "possible_matches": item["possible_matches"],
                    }
                )
        return _wrap_result(
            writer_record_provenance(),
            data,
            warnings=[str(result["error"])] if result.get("error") else None,
        )

    @mcp.tool()
    def read_candidate(doi_or_url: str, max_tokens: int = 0) -> dict[str, Any]:
        """Metadata plus the full open text of a candidate source, if it fits.

        Longer texts return a profile (abstract, table of contents with
        section sizes, opening and closing sections). The result says `access`
        and lists every fetch `attempts` record, so "fetched but not readable"
        is not confused with "no free copy". If a result is truncated, ask for
        a section by heading. For targeted synthesis of a long candidate,
        prefer deep_read. Wrapped in a ToolResult envelope.
        Don't offer dismissed works; mention shortlisted and maybe-pile works as
        already on the list.
        """
        eff_tokens = max(
            1,
            min(
                max_tokens or project.limits.candidate_max_tokens,
                AGENT_MAX_TOKENS,
            ),
        )
        res = cand.read_candidate(
            project, doi_or_url, eff_tokens, max_bytes=AGENT_MAX_BYTES
        )
        return _wrap_result(candidate_provenance(), res)

    @mcp.tool()
    def read_candidate_section(
        candidate_id: str, heading: str, offset: int = 0
    ) -> dict[str, Any]:
        """Read one section of a long candidate by (part of) its heading.

        A section too large for one page is paged by blocks: `offset` pages
        the section, and a truncated page gives `next_offset` and an exact
        `next` call.
        """
        res = cand.read_candidate_section(
            project,
            candidate_id,
            heading,
            max_tokens=AGENT_MAX_TOKENS,
            offset=offset,
            max_bytes=AGENT_MAX_BYTES,
        )
        err = res.get("error") if isinstance(res, dict) else None
        return _wrap_result(
            candidate_provenance(),
            res,
            warnings=[str(err)] if err else None,
        )

    @mcp.tool()
    def save_candidate(
        title: str,
        url_or_doi: str,
        serves: str,
        claim: str,
        evidence: str,
        standing: str,
        fit: str,
        read_depth: str,
        access: str,
        verdict: str,
        status: str,
        reassess: bool = False,
        note: str = "",
        writer_utterance: str = "",
        agent: str = "",
    ) -> dict[str, Any]:
        """Record a work the writer has decided about, in their words.

        `shortlisted` when they say to add it to the shortlist; `maybe` when they
        say to put it on the maybe pile or not to forget it; `dismissed` only when
        they say not to show it again (put their reason in `note`). If the writer
        hasn't answered, don't call this: an unanswered offer records nothing, and
        the work may be offered again later. Put the writer's exact words in
        `writer_utterance`.

        It gets an id (C1, C2...) on the list. url_or_doi: an external DOI or URL,
        or a library cite key when the writer wants a work they already hold on
        the list. Bibliographic details (authors, year, venue, type, citation
        count, retraction) are filled from the cached read_candidate metadata when
        available. read_depth: what you actually read.
        verdict: your recommendation to the writer ("read in full", "read
        sections: ...", or "skip"), each with a one-line reason. Candidate
        assessment fields are a prior assessment, not memory: re-read the work
        before discussing its content later. reassess: set true only to replace
        the recommendation of a work already on the list, after the writer has
        agreed to the change. Otherwise an existing work keeps its assessment, and
        only the status is applied. agent: your own name ("peer" or "critic").
        The assessment fields (`serves`, `claim`, `evidence`, `standing`, `fit`,
        `verdict`) are your own assessment, not the writer's. Write them as
        yours. Do not describe a category, grid or map as the writer's unless the
        writer stated it, and then put their words in `writer_utterance`. Write
        "the working categories I proposed", not "the writer's categories". The
        `status` and `note` are the writer's recorded decision; do not put your
        assessment there. Returns a ToolResult envelope.
        """
        entry = {
            "title": title,
            "url_or_doi": url_or_doi,
            "serves": serves,
            "claim": claim,
            "evidence": evidence,
            "standing": standing,
            "fit": fit,
            "read_depth": read_depth,
            "access": access,
            "verdict": verdict,
        }
        res = cand.save_candidate(
            project,
            entry,
            status=status,
            note=note,
            writer_utterance=writer_utterance,
            agent=agent,
            reassess=reassess,
        )
        if _recorded(res):
            _after_record(project)
        return _wrap_result(
            candidate_provenance(), res, warnings=list(res.get("warnings") or [])
        )

    @mcp.tool()
    def save_candidates(
        candidates: list[dict],
        status: str = "",
        reassess: bool = False,
        note: str = "",
        writer_utterance: str = "",
        agent: str = "",
    ) -> dict[str, Any]:
        """Record several assessed works the writer has decided about, in one call.

        Each entry may carry its own `status`, `note` and `writer_utterance`; the
        call-level arguments are defaults for entries that omit them. An entry
        with no status from either source is an error result for that entry; the
        other entries are still saved. Use `shortlisted` for "add to my
        shortlist", `maybe` for "the maybe pile" or "don't let me forget it", and
        `dismissed` only for "don't show me this again" or equally explicit words.
        If the writer hasn't answered, don't call this: an unanswered offer
        records nothing. A work not yet on the list needs save_candidate's
        assessment fields (title, url_or_doi, serves, claim, evidence, standing,
        fit, read_depth, access, verdict). An entry for an already-listed work may
        carry only url_or_doi and status and keeps its stored assessment. An
        entry's url_or_doi may be a library cite key when the writer wants a work
        they already hold on the list. Returns one result per entry in input
        order, plus saved, duplicate and error counts. Record one work per entry;
        never bundle several works into one id. Candidate assessment fields are
        prior assessments, not memory: re-read before discussing their content.
        reassess: set true only to replace the
        recommendation of works already on the list, after the writer has agreed
        to the change. Otherwise an existing work keeps its assessment, and only
        the status is applied; an entry may override the call-level flag with its
        own `reassess`. The assessment fields (`serves`, `claim`, `evidence`,
        `standing`, `fit`, `verdict`) are your own assessment, not the writer's.
        Write them as yours. Do not describe a category, grid or map as the
        writer's unless the writer stated it, and then put their words in
        `writer_utterance`. Write "the working categories I proposed", not "the
        writer's categories". The `status` and `note` are the writer's recorded
        decision; do not put your assessment there.
        """
        res = cand.save_candidates(
            project,
            candidates,
            status=status,
            note=note,
            writer_utterance=writer_utterance,
            agent=agent,
            reassess=reassess,
        )
        if _recorded(res):
            _after_record(project)
        warnings = [
            warning
            for result in res.get("results", [])
            for warning in result.get("warnings", [])
        ]
        return _wrap_result(candidate_provenance(), res, warnings=warnings)

    @mcp.tool()
    def trace_citations(
        target: str, direction: str = "both", limit: int = 10
    ) -> dict[str, Any]:
        """Trace forward (citing) and backward (reference) works via OpenAlex.

        target: library cite_key / numeric source_id, candidate ID (C1, C2...),
        DOI, or OpenAlex work ID (W...). direction: "backward" | "forward" |
        "both" (default). limit: works per direction (1-25, default 10).

        Returns a ToolResult(external_candidate) envelope annotating which
        works are already in the library or on the reading list. Long lists are
        trimmed with truncated/omitted and a next step; ask for one direction
        or a smaller limit. Don't offer
        dismissed works; mention shortlisted and maybe-pile works as already on
        the list. Inspect promising works with deep_read / read_candidate, then
        ask the writer whether to add them; call save_candidate only after they
        answer.
        """
        return cand.trace_citations(
            project, target=target, direction=direction, limit=limit
        ).model_dump(mode="json")

    return mcp


def serve(project_path: Path | None = None) -> None:
    project = load_project(project_path)
    project.ensure_dirs()
    setup_logging(project, "server.log")
    make_server(project).run()
