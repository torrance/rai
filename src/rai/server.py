"""The rai MCP server, started by OpenCode over stdio from the project folder."""

from __future__ import annotations

import functools
import logging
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
from .logs import setup_logging
from .manuscript import DRAFT_SUFFIXES, build_manuscript
from .memory import (
    CommitmentsStore,
    KnowledgeStore,
    agent_author,
    draft_rel,
    normalise_scope,
    notes_by_source,
    search_knowledge,
    sync_knowledge_index,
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
from .search import read_location as _read_location
from .search import search_with_status
from .store import (
    Store,
    is_metadata_only,
    read_unavailable_message,
)
from .tending import (
    TendEngine,
    apply_tend_plan,
    dismiss_tend_plan,
    format_tend_plan,
    pending_tend_plan,
)
from .usage import log_tool_call
from .verify import verify_quote as _verify_quote

INSTRUCTIONS = """\
rai gives you this project's library, two-plane working memory, and typed
ToolResult envelopes carrying origin, epistemic_status, and voice metadata:
- Maps point, sources prove. Cards (read_card) and briefs carry pipeline_summary
  (orientation_only); read_location, verify_quote, and verified passages from
  deep_read carry primary_source_excerpt.
- search_passages is the project's semantic + keyword passage search over the
  ingested library. Zotero tools find metadata or known items without semantic
  passage search.
- For broad questions over long library works or long external candidates (C*,
  DOI, URL), call deep_read: it runs bounded reading on [models].reading with
  automatic quotation verification and returns strict ToolResult envelopes.
- Use trace_citations to follow forward (citing) and backward (reference)
  citation links from a library cite_key, candidate C*, DOI, or OpenAlex ID.
- Agents are peer (default, research + working memory) and critic (adversarial
  draft interrogation, raises objections without editing working memory).
- Cite verbatim passages as [@cite_key, location], copied from verified output.
- The writer never edits .rai/ directly. Record writer dispositions immediately
  (resolve_objection, record_decision, revoke_decision, set_reading_status,
  save_candidate, save_candidates, decide_candidate, judge_library_match) and
  confirm in one line.
  Reading status belongs to the writer only; neither peer nor critic has a
  reading status.
- /wrap summarises the conversation with wrap_session (which stages sleep-time
  tending proposals when warranted). /tend inspects and reviews staged
  proposals via tend_memory only with explicit writer approval.
- Knowledge nodes (save_note, save_notes, revise_note, set_note_status) store
  agent_memory synthesis. Search with search_notes first and revise over
  duplicating.
"""

log = logging.getLogger("rai.server")


def _wrap_result(
    provenance: Any,
    data: Any,
    warnings: list[str] | None = None,
) -> dict[str, Any]:
    return ToolResult(
        provenance=provenance,
        data=data,
        warnings=list(warnings or []),
    ).model_dump(mode="json")


def _source_role(src: Any) -> str:
    try:
        return str(src["role"] or "")
    except (KeyError, IndexError, TypeError):
        return ""


def _node_authorship(
    agent: str, author: str, writer_utterance: str
) -> tuple[dict[str, Any], str]:
    """Authorship fields for a note an agent is saving, or an error message.

    A note is the writer's only when the agent says so and quotes the writer.
    """
    if str(author or "").strip().lower() == "writer":
        if not str(writer_utterance or "").strip():
            return {}, (
                "A note authored by the writer needs writer_utterance: their "
                "exact words. If the idea is yours, leave author as agent."
            )
        return (
            {
                "author": "writer",
                "recorded_by": agent,
                "writer_utterance": writer_utterance,
                "confirmed_by_writer": True,
            },
            "",
        )
    return {"author": agent_author(agent), "recorded_by": agent}, ""


SEARCH_DEGRADED_WARNING = (
    "Meaning-based search is unavailable (embedding service unreachable); these are "
    "keyword matches only."
)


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
    """Rebuild the briefing (and so the memory folder) after anything is recorded.

    OpenCode re-reads the briefing every turn, so a stale one means the agent does not
    see what it has just recorded. A rebuild failure never fails the tool.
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

    def knowledge() -> KnowledgeStore:
        return KnowledgeStore(project)

    def reindex_notes() -> str:
        try:
            result = sync_knowledge_index(project)
            return str(result.get("warning", ""))
        except Exception as exc:  # noqa: BLE001 - a node is still saved
            return (
                "The node was saved, but the search index could not be updated "
                f"({exc}); run `rai refresh`."
            )

    @mcp.tool()
    def search_passages(
        query: str,
        kind: str = "text",
        limit: int = 8,
        sources: list[str] | None = None,
        per_source_limit: int = 0,
    ) -> dict[str, Any]:
        """Semantic + keyword search over the project's ingested library.

        This is the passage search for the writer's sources: everything rai has
        ingested (the project's Zotero scope and sources-local/), not just
        Zotero metadata. The Zotero tools find items or read one known item;
        they do not provide a library passage search.

        kind="text" (default) searches passages; kind="card" searches source
        cards, which is the quick way to find which sources are about a topic.
        limit caps results (at most 20). sources restricts the search to those
        cite keys or numeric source ids (omit for the whole library); an unknown
        key returns an error inside data. per_source_limit caps hits per source
        (0 = no cap); use 2 for a library-wide sweep so one long book does not
        fill the results.

        Snippets are cut to about 150 words; call read_location or deep_read
        around hits before summarising or quoting. Wrapped in a ToolResult
        envelope with provenance metadata.
        """
        prov = (
            pipeline_summary_provenance(stage="card")
            if kind == "card"
            else primary_excerpt_provenance(verified=False)
        )
        s = store()
        try:
            hits, degraded = search_with_status(
                s,
                query,
                kind=kind,
                limit=min(limit, 20),
                sources=sources,
                per_source_limit=per_source_limit,
            )
            roles = {
                r["cite_key"]: str(r["role"] or "")
                for r in s.conn.execute("SELECT cite_key, role FROM sources")
            }
            # Whose words each hit holds. One response can mix a book and the
            # writer's own notes, so the label belongs to the hit.
            by_source = notes_by_source(project)
            for hit in hits:
                related = by_source.get(hit.get("cite_key"), [])
                if related:
                    # Prior thinking about this source, at the moment it is relevant.
                    hit["related_notes"] = related[:3]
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
                            hit["writer_comments"] = comments[:3]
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
            warnings = [SEARCH_DEGRADED_WARNING] if degraded else []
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
            return _wrap_result(prov, hits, warnings=warnings or None)
        except (ValueError, RuntimeError) as exc:
            return _wrap_result(prov, [{"error": str(exc)}], warnings=[str(exc)])
        finally:
            s.close()

    @mcp.tool()
    def read_location(
        source: str, location: str, radius: int = 2, max_tokens: int = 8000
    ) -> dict[str, Any]:
        """Read the exact text around a location in a source.

        source: cite key (or numeric source_id). location: as given in search
        results, e.g. "p. 79", "pp. 79-81", "ch. 4 para 12", "paras 3-7",
        "seq:120", or a heading's words. Use location="toc" for the source's
        full heading outline with locations. radius widens by pages (PDF) or
        paragraphs. Wrapped in a ToolResult envelope.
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
            res = _read_location(s, source, location, radius, max_tokens)
            err = res.get("error") if isinstance(res, dict) else None
            return _wrap_result(
                writer_prose_provenance()
                if _source_role(src) == "writer_notes"
                else primary_excerpt_provenance(
                    source_key=source_key, verified=err is None
                ),
                res,
                warnings=[str(err)] if err else None,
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
    ) -> dict[str, Any]:
        """Bounded deep reading over a library source OR an external candidate.

        Uses [models].reading to read the relevant section or retrieved hits,
        synthesise targeted findings for ``question``, and verify quotations
        automatically.

        target: library cite_key / numeric source_id, candidate ID (C1, C2...),
        DOI, or URL. location_or_section: optional chapter, page range, or
        candidate heading. query: optional keyword focus. question: specific
        analytical question to answer from the text. Returns a ToolResult.
        """
        return _deep_read(
            project,
            target=target,
            location_or_section=location_or_section,
            query=query,
            question=question,
        ).model_dump(mode="json")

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
            return _wrap_result(
                Provenance(
                    origin=Origin.WRITER_RECORD,
                    epistemic_status=EpistemicStatus.AUTHORITATIVE,
                    voice=VoiceOwner.WRITER,
                    source_key=str(src["key"] or ""),
                    warning=(
                        "The writer's own reading trail. A highlight's text is the "
                        "source's wording; comments and notes are the writer's words."
                    ),
                ),
                {
                    "cite_key": str(src["cite_key"]),
                    "total": len(rows),
                    "annotations": rows[: max(1, min(limit, 200))],
                },
            )
        finally:
            s.close()

    @mcp.tool()
    def read_card(cite_key: str, part: str = "both") -> str:
        """A source's general card and/or project note. part: general|project|both."""
        s = store()
        try:
            source = s.source(cite_key)
        finally:
            s.close()
        if source is not None and not has_card(source):
            return no_card_message(str(source["cite_key"]), source)
        return _read_card(project, cite_key, part)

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
            path = build_card(project, s, source, say=log.info)
            return f"Rebuilt {project.rel(path)}."
        finally:
            s.close()

    @mcp.tool()
    def refresh_chapter(path: str) -> str:
        """Rebuild the note and claims for one draft file, e.g. drafts/intro.md."""
        rel = draft_rel(project, path)
        target = (project.root / rel).resolve()
        if (
            not target.is_relative_to(project.drafts_dir.resolve())
            or target.suffix.lower() not in DRAFT_SUFFIXES
        ):
            return f"{path!r} is not a draft file under drafts/."
        if not target.exists():
            return f"No draft file {path!r}."
        done = build_manuscript(project, only=target, force=True, say=log.info)
        return f"Rebuilt {len(done)} chapter note(s) and the manuscript map."

    @mcp.tool()
    def update_claim(
        claim_id: str,
        status: str,
        evidence: list[dict[str, Any]],
        agent: str = "",
    ) -> dict[str, Any]:
        """Record a claim check in the commitments ledger (returns ToolResult).

        status: supported | partly supported | contradicted | unsupported |
        unchecked. evidence: list of {"citation": "[@key, p. 4]", "note": "..."}
        drawn from passages you have read. agent: your own name, "peer" or
        "critic".
        """
        res = commitments().update_claim(claim_id, status, evidence, agent=agent)
        if _recorded(res):
            _after_record(project)
        return _wrap_result(
            agent_memory_provenance(
                warning="A claim check is the agent's reading of the library, "
                "not the writer's record."
            ),
            res,
        )

    @mcp.tool()
    def read_notes(
        what: str,
        file: str = "",
        status: str = "",
        limit: int = 0,
        note_id: str = "",
        include_deleted: bool = False,
        source: str = "",
        kind: str = "",
    ) -> str:
        """Read one of the project's internal notes.

        what: brief | corpus_map | manuscript_map | chapter_note (with file=, a
        draft path) | claims | objections (optionally file=, and status= open,
        will_address, answered, dismissed or unresolved) | decisions | reading |
        sources | candidates (optionally status= shortlisted, maybe, read,
        dismissed or possible_match) |
        sessions (summaries of past conversations, newest
        first; limit= how many, default 5) | pairings (library sources already
        cited together in notes, claims or reports) | notes (knowledge nodes;
        status= active, superseded, archived or all; source= filters by cite key;
        session summaries are left out unless status=all or kind=episode; kind=
        concept_note, tension, source_bridge, thread or episode) |
        note (with note_id=, e.g. K7; include_deleted=True for an archived or
        superseded node) | pending_tend (staged memory-tending proposals).
        """
        return notes_view.read_notes(
            project,
            what,
            file,
            status,
            limit,
            note_id,
            include_deleted,
            source,
            kind,
        )

    @mcp.tool()
    def list_sessions(
        since: str = "", until: str = "", limit: int = 20
    ) -> dict[str, Any]:
        """List earlier sessions, newest first: handle (S14), first and last date, which
        agents took part, number of turns, and the digest's title and one-line summary.
        The title and summary are a model's summary, for finding sessions; "digest":
        "pending" means it has not been summarised yet. Use this for questions like
        "when did we ..." or "what did we do last week", then read_history to read one.

        since, until: dates as YYYY-MM-DD, inclusive. limit: default 20, at most 100.
        """
        from .history_index import list_sessions as history_list_sessions

        result = history_list_sessions(project, since=since, until=until, limit=limit)
        warning = str(result.get("warning") or "")
        return _wrap_result(
            digest_provenance(), result, warnings=[warning] if warning else None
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
        included.

        Returns "hits": turns that match, best first. Each hit gives:
          ref: the session and turn, e.g. "S14 T32"
          date: when it was said
          speaker / said_by: who said it.
            writer = the writer's own words on that date (they may have changed their
                     mind since);
            peer, critic, agent = an AI agent's words (often yours, in an earlier
                     session): suggestions or readings that may be wrong, never
                     evidence;
            tool = what a tool returned at that time.
          text: a clipped snippet. Before you quote or report it, call the read_history
                call given in "read" to see the full turn and its context.
          later_matches: newer turns that also match. If there are any, read them
                before relying on this one: the topic came up again.
        Also returns "sessions": up to 3 session digests that match.
        These are a model's summaries, useful for finding where to look. Never report
        them as what was said.

        mode: "hybrid" (default: meaning and keywords), "exact" (the exact phrase,
          ignoring case: use it for names, titles and quoted words), "semantic" (meaning
          only).
        speaker: "" (default: the writer and the agents, no tool output), "writer",
          "peer", "critic" or "tool".
        since, until: dates as YYYY-MM-DD, inclusive.
        session: one session only, e.g. "S14".
        limit: at most 20 (default 8).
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
            limit=limit,
        )
        return _wrap_result(
            history_provenance(), result, warnings=result.get("warnings") or None
        )

    @mcp.tool()
    def read_history(
        session: str,
        from_turn: int = 0,
        to_turn: int = 0,
        include_tool_output: bool = False,
    ) -> dict[str, Any]:
        """Read turns of one earlier session word for word.

        session: e.g. "S14" (from list_sessions or a search hit).
        from_turn, to_turn: inclusive turn numbers; at most 40 turns per call. Omit both
          to get the session's digest (a model's summary) and its first 20 turns.
        include_tool_output: false (default) shortens tool output to one line.

        Each turn gives its ref, date, time, speaker and said_by (see search_history).
        A turn the writer asked rai to forget shows as "[forgotten at the writer's
        request]": do not guess what it said.
        """
        from .history_index import read_history as history_read_history

        result = history_read_history(
            project,
            session,
            from_turn=from_turn,
            to_turn=to_turn,
            include_tool_output=include_tool_output,
        )
        warnings = [
            str(value)
            for value in (result.get("warning"), result.get("error"))
            if value
        ]
        return _wrap_result(history_provenance(), result, warnings=warnings or None)

    @mcp.tool()
    def read_note(note_id: str, include_deleted: bool = False) -> str:
        """Read one knowledge node in full, including evidence and links.

        Archived or superseded nodes need include_deleted=True.
        """
        return notes_view.read_note(project, note_id, include_deleted)

    @mcp.tool()
    def search_notes(
        query: str,
        limit: int = 8,
        include_deleted: bool = False,
        kind: str = "",
        include_sessions: bool = False,
    ) -> dict[str, Any]:
        """Semantic + keyword search over working notes (returns ToolResult).

        Use this before writing a node, to find one to revise instead of
        duplicating it. Nodes are prior agent synthesis, not source evidence.

        Session summaries are left out, because there are many and they would
        crowd the notes out: pass include_sessions=True to search them too (or
        read_notes("sessions") to read them in order). kind restricts the search to
        one kind: concept_note, tension, source_bridge, thread or episode.
        """
        prov = agent_memory_provenance()
        try:
            hits = search_knowledge(
                project,
                query,
                limit=min(limit, 20),
                kind=kind,
                exclude_kinds=() if include_sessions else ("episode",),
                include_inactive=include_deleted,
            )
            return _wrap_result(prov, hits)
        except (ValueError, RuntimeError) as exc:
            return _wrap_result(prov, [{"error": str(exc)}], warnings=[str(exc)])

    @mcp.tool()
    def save_note(
        title: str,
        abstract: str,
        body: str = "",
        sources: list[str] | None = None,
        evidence: list[dict] | None = None,
        links: dict | None = None,
        kind: str = "concept_note",
        agent: str = "",
        author: str = "agent",
        writer_utterance: str = "",
    ) -> dict[str, Any]:
        """Record one knowledge node. Only when the writer asks you to.

        title: a short handle. abstract: a one- or two-sentence gist, maintained
        as the node changes. body: free-form, as long as it needs to be. sources:
        cite keys or candidate ids the node is about. evidence: list of
        {"cite_key", "location", "quote"?}; quotations are checked against the
        library before they are stored. links: {"nodes": [...], "decisions":
        [...], "anchors": [...], "questions": [...]}. kind: concept_note |
        tension | source_bridge | thread. agent: your own name, "peer" or
        "critic". author: "agent" (default) for your own synthesis, or "writer"
        when the note records the writer's own idea, with their exact words in
        writer_utterance. Never mark your own synthesis as the writer's. Returns
        a ToolResult with the new id.
        """
        stamp, problem = _node_authorship(agent, author, writer_utterance)
        if problem:
            return _wrap_result(
                agent_memory_provenance(),
                {"ok": False, "error": problem},
                warnings=[problem],
            )
        result = knowledge().create_node(
            title=title,
            abstract=abstract,
            body=body,
            kind=kind,
            sources=sources,
            citations=evidence,
            links=links,
            **stamp,
        )
        if result.get("ok"):
            warning = reindex_notes()
            if warning:
                result.setdefault("warnings", []).append(warning)
            _after_record(project)
        return _wrap_result(
            agent_memory_provenance(),
            result,
            warnings=list(result.get("warnings") or []),
        )

    def _note_text(value: Any) -> str:
        return value.strip() if isinstance(value, str) else ""

    def _missing_field(entry: dict, field: str) -> str:
        """Explain a missing required field, including where it actually is."""
        label = (
            "A note needs a title"
            if field == "title"
            else "A note needs an abstract: a one- or two-sentence gist"
        )
        places = []
        for key, value in entry.items():
            if isinstance(value, dict) and _note_text(value.get(field)):
                places.append(f"{key}.{field}")
            elif isinstance(value, list):
                for index, item in enumerate(value):
                    if isinstance(item, dict) and _note_text(item.get(field)):
                        places.append(f"{key}[{index}].{field}")
        message = f"{label} as a sibling of the other note fields."
        message += " Received keys: " + ", ".join(sorted(map(str, entry))) + "."
        if places:
            message += f" Found {field!r} under {places[0]}."
        return message

    @mcp.tool()
    def save_notes(notes: list[dict], agent: str = "") -> dict[str, Any]:
        """Record several knowledge nodes in one call (returns ToolResult).

        Each entry has the same fields as save_note; agent is your own name
        ("peer" or "critic"). Returns per-entry results
        plus saved and errors counts inside data.
        """
        if not notes:
            return _wrap_result(
                agent_memory_provenance(),
                {"ok": False, "error": "No notes supplied."},
                warnings=["No notes supplied."],
            )
        results = []
        saved = errors = 0
        ks = knowledge()
        for entry in notes:
            if not isinstance(entry, dict):
                results.append({"ok": False, "error": "Each note must be an object."})
                errors += 1
                continue
            title = _note_text(entry.get("title"))
            abstract = _note_text(entry.get("abstract"))
            if not title or not abstract:
                results.append(
                    {
                        "ok": False,
                        "error": _missing_field(
                            entry, "title" if not title else "abstract"
                        ),
                    }
                )
                errors += 1
                continue
            stamp, problem = _node_authorship(
                agent,
                _note_text(entry.get("author")) or "agent",
                _note_text(entry.get("writer_utterance")),
            )
            if problem:
                results.append({"ok": False, "error": problem})
                errors += 1
                continue
            result = ks.create_node(
                title=title,
                abstract=abstract,
                body=_note_text(entry.get("body")),
                kind=_note_text(entry.get("kind")) or "concept_note",
                sources=entry.get("sources"),
                citations=entry.get("evidence") or entry.get("citations"),
                links=entry.get("links"),
                **stamp,
            )
            if result.get("ok"):
                saved += 1
            else:
                errors += 1
            results.append(result)
        warning = reindex_notes() if saved else ""
        if saved:
            _after_record(project)
        return _wrap_result(
            agent_memory_provenance(),
            {
                "ok": True,
                "saved": saved,
                "errors": errors,
                "results": results,
                "warning": warning,
            },
            warnings=[warning] if warning else None,
        )

    @mcp.tool()
    def revise_note(
        note_id: str,
        title: str | None = None,
        abstract: str | None = None,
        body: str | None = None,
        sources: list[str] | None = None,
        evidence: list[dict] | None = None,
        links: dict | None = None,
        kind: str | None = None,
        agent: str = "",
        writer_utterance: str = "",
        make_writer_note: bool = False,
    ) -> dict[str, Any]:
        """Append a revised version of an active knowledge node, keeping history.

        A note the writer authored stays theirs: you may add to its body (send
        the existing body followed by your addition) but not retitle it or change
        its abstract unless they tell you to (writer_utterance, their words).
        For a note you wrote, writer_utterance records that the writer reviewed
        and agreed with your change; the note stays yours. Only
        make_writer_note=True, which needs their words in writer_utterance and is
        for when the writer says the idea is theirs, makes it the writer's.

        Supply only the fields that change; the rest are kept. Archived or
        superseded nodes cannot be revised: create a new node and link the old
        one. agent: your own name, "peer" or "critic". Returns a ToolResult.
        """
        said = writer_utterance.strip()
        if make_writer_note and not said:
            err = "make_writer_note needs the writer's exact words in writer_utterance."
            return _wrap_result(
                agent_memory_provenance(),
                {"ok": False, "error": err},
                warnings=[err],
            )
        current = knowledge().node(note_id)
        theirs = (
            current is not None
            and current.author == "writer"
            and current.confirmed_by_writer
        )
        if said and (make_writer_note or theirs):
            stamp: dict[str, Any] = {
                "author": "writer",
                "recorded_by": agent,
                "writer_utterance": writer_utterance,
                "confirmed_by_writer": True,
            }
        elif said and current is not None:
            # They agreed with the agent's note or change: endorsed, not authored.
            stamp = {
                "author": current.author,
                "recorded_by": agent,
                "writer_utterance": writer_utterance,
                "confirmed_by_writer": True,
            }
        else:
            stamp = {"author": agent_author(agent), "recorded_by": agent}
        result = knowledge().revise_node(
            note_id,
            kind=kind,
            title=title,
            abstract=abstract,
            body=body,
            sources=sources,
            citations=evidence,
            links=links,
            **stamp,
        )
        if result.get("ok"):
            warning = reindex_notes()
            if warning:
                result.setdefault("warnings", []).append(warning)
            _after_record(project)
        return _wrap_result(
            agent_memory_provenance(),
            result,
            warnings=list(result.get("warnings") or []),
        )

    @mcp.tool()
    def set_note_status(
        note_id: str, status: str, note: str = "", writer_utterance: str = ""
    ) -> dict[str, Any]:
        """Move a knowledge node to the archive. Accepts 'deleted' or 'archived'.

        Archived nodes stay in the ledger, are readable with include_deleted=True,
        and cannot be reactivated or revised. A note the writer authored is
        archived only when they say so: pass their words as writer_utterance.
        Returns a ToolResult.
        """
        normalized = str(status).strip().lower()
        if normalized not in {"deleted", "archived"}:
            err = (
                "Only status='deleted' or 'archived' is accepted. "
                "Inactive nodes cannot be reactivated; create a new node instead."
            )
            return _wrap_result(
                agent_memory_provenance(),
                {"ok": False, "error": err},
                warnings=[err],
            )
        target = knowledge().node(note_id)
        if target is not None and target.author == "writer":
            if not writer_utterance.strip():
                err = (
                    f"{target.id} is the writer's own note: archive it only when the "
                    "writer says so, and pass their words as writer_utterance."
                )
                return _wrap_result(
                    agent_memory_provenance(),
                    {"ok": False, "error": err},
                    warnings=[err],
                )
            note = f'{note} (the writer said: "{writer_utterance.strip()}")'.strip()
        result = knowledge().archive_node(note_id, note)
        if result.get("ok"):
            warning = reindex_notes()
            if warning:
                result.setdefault("warnings", []).append(warning)
            _after_record(project)
        return _wrap_result(
            agent_memory_provenance(),
            result,
            warnings=list(result.get("warnings") or []),
        )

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
    def wrap_session(
        discussed: str,
        understandings: list[str | dict[str, str]],
        left_off: str,
        agent: str = "",
        reports: list[str] | None = None,
        replaces: str = "",
        notes: list[str] | None = None,
        title: str = "",
        session: str = "",
    ) -> dict[str, Any]:
        """Record a summary of this conversation (what /wrap asks for).

        session: normally omitted; rai finds the session itself.

        understandings: each is {"text": "...", "author": "writer" | "agent"},
        saying whose idea it was; a plain string means the author is unknown.

        title: 3-8 words naming the session's main topic.

        Stores an episodic KnowledgeNode, runs sleep-time tending analysis when
        warranted to stage candidate memory consolidations, and rebuilds the
        session briefing. Returns a ToolResult envelope.
        """
        # Neither the agent nor this server knows which OpenCode session is calling,
        # and asking OpenCode from inside a tool call can stall: its service may not
        # answer `session list` while it waits for this call to finish. So no lookup
        # is made here. The session is linked to the episode afterwards, by time,
        # the next time `rai status`, `rai open` or `rai wrap` runs.
        res = TendEngine(project).wrap_session(
            discussed=discussed,
            understandings=understandings,
            left_off=left_off,
            agent=agent,
            reports=reports,
            replaces=replaces,
            note_ids=notes,
            title=title,
            session=session.strip(),
        )
        return _wrap_result(
            agent_memory_provenance(),
            res,
            warnings=list(res.get("warnings") or []),
        )

    @mcp.tool()
    def tend_memory(
        action: str = "inspect",
        op_ids: list[str] | None = None,
        edits: dict[str, Any] | None = None,
        episode_id: str = "",
    ) -> dict[str, Any]:
        """Inspect, analyze, approve, skip, or dismiss sleep-time tending plans.

        action:
        - "inspect": show currently staged operations in .rai/pending_tend.json.
        - "analyze": run tending analysis (around episode_id or overlapping active
          K* nodes) and stage a fresh TendPlan.
        - "approve": apply the op_ids the writer has confirmed, with optional
          per-op edits dict. op_ids is required: show the writer each operation
          first and never approve in bulk. Approving an ask_writer op only marks
          it answered; to record a decision, call record_decision with the
          writer's own words.
        - "skip": mark op_ids (or all pending ops if omitted) as skipped.
        - "dismiss": clear all pending tending proposals without applying them.
        Returns a ToolResult envelope.
        """
        act = action.strip().lower()
        prov = agent_memory_provenance()
        if act == "inspect":
            plan = pending_tend_plan(project)
            payload = (
                {
                    **plan.model_dump(mode="json"),
                    "summary": format_tend_plan(plan),
                    "detail": format_tend_plan(plan, verbose=True, project=project),
                }
                if plan is not None
                else {"operations": [], "summary": format_tend_plan(None)}
            )
            return _wrap_result(prov, payload)

        if act == "analyze":
            plan = TendEngine(project).plan_manual(episode_id=episode_id)
            if plan is None:
                return _wrap_result(
                    prov,
                    {
                        "ok": True,
                        "operations": [],
                        "summary": "No tending proposals generated.",
                    },
                )
            return _wrap_result(
                prov,
                {
                    **plan.model_dump(mode="json"),
                    "summary": format_tend_plan(plan),
                    "detail": format_tend_plan(plan, verbose=True, project=project),
                },
            )

        if act == "dismiss":
            return _wrap_result(prov, dismiss_tend_plan(project))

        if act in {"approve", "skip"}:
            plan = pending_tend_plan(project)
            if plan is None:
                return _wrap_result(
                    prov,
                    {"ok": True, "applied": 0, "skipped": 0, "errors": []},
                )
            decisions: dict[str, dict[str, Any]] | None = None
            target_ids = list(op_ids or [])
            if act == "approve" and not target_ids:
                err = (
                    "approve needs op_ids; show the writer each operation and "
                    "approve only those they confirm."
                )
                return _wrap_result(prov, {"ok": False, "error": err}, warnings=[err])
            if not target_ids and act == "skip":
                target_ids = [
                    op.op_id for op in plan.operations if op.status == "pending"
                ]
            if target_ids:
                decisions = {}
                for oid in target_ids:
                    if act == "skip":
                        decisions[oid] = {"action": "skip"}
                    else:
                        op_edits: dict[str, Any] = {}
                        if isinstance(edits, dict):
                            if oid in edits and isinstance(edits[oid], dict):
                                op_edits = dict(edits[oid])
                            elif len(target_ids) == 1:
                                op_edits = dict(edits)
                        decisions[oid] = {
                            "action": "edit" if op_edits else "approve",
                            "edits": op_edits,
                        }
            # Never approve_all from the MCP server: only the writer, at the
            # CLI, may sweep a whole plan.
            res = apply_tend_plan(project, decisions=decisions)
            return _wrap_result(
                prov,
                res,
                warnings=list(res.get("errors") or []),
            )

        err = (
            f"Unknown tend_memory action {action!r}. "
            "Use inspect, analyze, approve, skip, or dismiss."
        )
        return _wrap_result(prov, {"ok": False, "error": err}, warnings=[err])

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

        Call only after the writer has answered: "yes, C2 is the Öcalan in my
        library" (same=true), "no, C9 isn't that Ostrom" (same=false). Also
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
        section sizes, opening and closing sections). For targeted synthesis of
        a long candidate, prefer deep_read. Wrapped in a ToolResult envelope.
        Don't offer dismissed works; mention shortlisted and maybe-pile works as
        already on the list.
        """
        res = cand.read_candidate(project, doi_or_url, max_tokens or None)
        return _wrap_result(candidate_provenance(), res)

    @mcp.tool()
    def read_candidate_section(candidate_id: str, heading: str) -> dict[str, Any]:
        """Read one section of a long candidate by (part of) its heading."""
        res = cand.read_candidate_section(project, candidate_id, heading)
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
        Returns a ToolResult envelope.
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
        own `reassess`.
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
        works are already in the library or on the reading list. Don't offer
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
