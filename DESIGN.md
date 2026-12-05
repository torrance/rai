# DESIGN.md: how rai works

This document describes the clean-slate v2 architecture of **rai** (Research AI) for technical readers, maintainers, and power users who want an exact mental model without reverse-engineering every module.

## 30-second overview

rai is a local research harness for long-form non-fiction. It:

1. Extracts sources from read-only Zotero local API storage or `sources-local/` into location-addressable text blocks.
2. Embeds overlapping chunks into SQLite (FTS5 keyword search + sqlite-vec / NumPy vector search merged by Reciprocal Rank Fusion).
3. Runs structured **Context-First** LLM pipelines (`PROMPT_VERSION = "5"`) storing **canonical JSON** state for source cards, project relevance notes, corpus maps, chapter notes and manuscript maps; claim checks are append-only ledger events rendered to `.rai/claims.md` (Markdown is only a one-way human view).
4. Organises durable memory across **two explicit planes** (`CommitmentsStore` for writer records, Critic objections, candidates and claim checks + `KnowledgeStore` for the episodic/semantic working-note graph) with automated sleep-time analysis staged by `TendEngine` for explicit writer approval.
5. Enforces a typed **provenance boundary** (`Provenance` + `ToolResult[T]` envelopes on structured MCP responses; compiled XML attributes in `.rai/brief.md`).
6. Serves two primary OpenCode agents (**Peer** and **Critic**), keeping raw reading bounded inside an internal `deep_read` MCP tool (`[models].reading`) with automatic quotation verification and no manuscript-prose generation.

---

## 1. Three-layer separation

```text
┌──────────────────────────────────────────────────────────────────────┐
│ 1. Harness (CLI, pipelines, prompts, provenance, templates)          │
└───────────────────────────────┬──────────────────────────────────────┘
                                │ reads / compiles / serves
┌───────────────────────────────▼──────────────────────────────────────┐
│ 2. Writer's Project (project files and state)                        │
│    project.md, drafts/, sources-local/, references.bib, rai.toml     │
│    reports/             ← human-readable outputs from agents         │
│    .opencode/, AGENTS.md, opencode.jsonc  ← synced by `rai sync`     │
│    .rai/                ← SQLite index, canonical JSON, ledgers      │
└───────────────────────────────┬──────────────────────────────────────┘
                                │ stdio MCP + instructions (.rai/brief.md)
┌───────────────────────────────▼──────────────────────────────────────┐
│ 3. OpenCode 2 Runtime                                                │
│    Primary agents: peer ([models].research) | critic ([models].sparring)│
│    Subagents: disabled globally                                      │
│    MCP servers: rai (with internal deep_read on reading), zotero, papers│
└──────────────────────────────────────────────────────────────────────┘
```

The harness checkout and writer projects are independent: rai can be installed anywhere, and a project can live anywhere. The harness repository tracks no writer project files or ad-hoc review artifacts. Each project has one `rai.toml`; settings it omits use rai's built-in defaults. Secrets are read from the shell, then the project's `.env`, then `${XDG_CONFIG_HOME:-$HOME/.config}/rai/env`; the harness checkout is never searched for secrets.

---

## 2. Core invariants & technologies

| Layer / Component | Responsibility | Guarantee |
| --- | --- | --- |
| **PyMuPDF & CPU Docling** | PDF/EPUB/HTML block extraction | Printed page labels preserved; `needs_ocr` / `low_text` quality gates (no silent OCR guessing) |
| **Metadata-only sources** | Zotero items with no file attachment | `status=metadata_only`: bibliographic record, reading status and the writer's Zotero notes only; no blocks, chunks or card. A file attachment that is missing on disk remains a skip, so text is never silently discarded. |
| **Pandoc-based Markdown/Typst parser** | Draft AST & claim extraction | Exact paragraph indexing + cited key tracking into the claims ledger & `.rai/citations.json`; regex fallback when Pandoc is unavailable |
| **Hybrid retrieval** | `search_passages` & `search_knowledge` | SQLite FTS5 + sqlite-vec/NumPy fused with Reciprocal Rank Fusion (`1 / (60 + rank + 1)` for 1-based ranks) |
| **`verify_quote`** | Exact, elided, & RapidFuzz quote check | Normalizes NFKC/hyphens/dashes; returns `exact | near | elsewhere | not_found` |
| **Typed `Provenance`** | `provenance.py` (`Origin`, `EpistemicStatus`, `VoiceOwner`) | Separates writer prose and records, project specs, primary excerpts, pipeline orientation, agent synthesis, external candidates and harness text |
| **Hardened `llm.py`** | Structured JSON extraction/synthesis | Defensive JSON cleanup + invalid-JSON retry; transient transport errors and HTTP 408/409/425/429/500/502/503/504 retried with backoff and a 10 s connect timeout; one `_post` stops scheduling retries after its 600 s deadline and reports a read timeout rather than retrying it; a model that rejects response_format is remembered and later calls ask for JSON in the prompt; Pydantic validation, where present, is done by the caller |

All chat stages (`reading`, `summarising`, `research`, `sparring`) run on OpenCode Go. Only `embedding` runs on Ollama.

---

## 3. Canonical JSON vs. one-way Markdown renders

v2 eliminates Markdown-as-database round-tripping:

- **Canonical truth** lives in `.rai/cards/<cite_key>.json`, `.rai/sources/<cite_key>.json`, `.rai/corpus/map.json`, `.rai/manuscript/<chapter>.json`, `.rai/manuscript/map.json`, `.rai/pending_tend.json`, the append-only ledgers in `.rai/ledger/` (which also hold the claims; `.rai/claims.md` is a rendered view), and SQLite `library.db`.
- **`staleness`** compares source hashes, stage model identifiers, per-artefact prompt version (a hash of just the prompts that artefact is built from, `llm.ARTEFACT_PROMPTS`; the global `PROMPT_VERSION` is a manual "rebuild everything" epoch), and upstream JSON hashes directly.
- **Markdown renders** (`.rai/cards/<cite_key>.md`, `.rai/sources/<cite_key>.md`, `.rai/corpus/map.md`, `reports/reading-list.md`, etc.) are strictly derived views for human reading or MCP string display—never parsed back into state.

---

## 4. Two-Plane Working Memory (`memory.py`) and Sleep-Time Tending (`tending.py`)

Working memory separates binding writer authority from evolving research synthesis:

### Plane 1: `CommitmentsStore` (`.rai/ledger/commitments.jsonl`)
Append-only JSONL with per-record provenance. It holds writer-authoritative state and the agent/external records that are explicitly labelled as such:
- **Objections (`O*`)**: `open | will_address | answered | dismissed`, with `draft_changed_since` staleness detection. Raised by Critic (`agent_memory` synthesis until disposed by writer via `resolve_objection`).
- **Decisions (`D*`)**: writer choices in their own words (`record_decision` / `revoke_decision`).
- **Writer reading log**: `not read | skimmed | read | studied` per library `source_key`, or per `candidate:C*` for a listed work not in the library. A held listed work merges its C record and library record by latest `ts` (the library record wins an exact tie); that effective record drives the reading list, briefing, source card, sources view and the annotated-but-unrecorded count. Each record has a `scope`: empty for the whole work, `recommended` for the part the reading list recommends, or the writer's words for a named part. A work is done when its status is read or studied and its scope is the whole work or the recommended part; a partial read stays in its list section. Strictly writer-only; agents have no reading status.
- **Candidate list (`C*`)**: works the writer has decided about (`shortlisted | maybe | dismissed`), with bibliographic metadata and separate assessment and decision provenance. A work is recorded only when the writer says "add this to my shortlist", "put this on the maybe pile", or "don't show me this again"; an unanswered offer records nothing and may be offered again later. At display time matching is: (1) the latest writer-only `library_match` judgement (`same` or `different`, writer words required); a present `same` source wins, a `different` source is rejected, and a confirmed source no longer in the library suppresses automatic fallback; (2) a certain match by DOI/URL/OpenAlex identifier or ISBN; (3) title and first-two-author surnames; (4) otherwise every possible title match (`POSSIBLE_SCORE` 85) is kept, with the first three shown in chat for the writer to settle; dismissed works get none (their status stays unchanged). A matched candidate is shown with an **In your library** marker, using the library source's title, authors and year; the match is derived and no candidate status is recorded for it. A list entry for a held work uses the immutable `source:<sources.key>` reference; `save_candidate` also accepts a library cite key, DOI, URL or stored identifier and converts it to that reference. A definite library match is reused rather than duplicated, a possible match must be settled by the writer first, and writer-notes sources are never addable. Re-saving an existing entry appends a `reassess` event only when the call sets `reassess=true`; without it, changed assessment text is ignored and only the status applies. A reassessment event contains only changed non-empty fields; replay replaces those fields and updates the assessing agent's provenance. Empty fields leave the stored assessment alone. A reading record is independent, so a reassessment never moves a read work out of Read. The reading list has four sections, each work in exactly one: Shortlisted and Maybe pile (their status, unless done), Read (shortlisted or maybe works whose reading record is read or studied for the whole work or the recommended part), and Not shown again (dismissed, whatever the reading record says). Library presence is only a marker and never decides the section or order. Library sources keep every known identifier in `source_identifiers`; `refs.isbn13` validates ISBN checksums and converts ISBN-10s to ISBN-13, and `refs.ref_key` canonicalizes them as `isbn:…` and preserves `source:…` references unchanged.
- **Claim checks**: draft-anchored claims synced from `drafts/`, with checking status and evidence. The claim wording is a pipeline model's paraphrase; a status is the checking agent's reading, never the writer's word.

### Plane 2: `KnowledgeStore` (`.rai/ledger/knowledge.jsonl` + SQLite `knowledge_nodes*`)
Unified **episodic + semantic graph** (`K*` IDs) with per-node provenance: mostly `agent_memory`, plus writer-authored notes and pipeline-recorded recovery episodes.
- **Kinds**: `episode` (session `/wrap` record with `discussed`, `understandings`, `left_off`, `reports`, linked `notes`), `concept_note`, `tension`, `source_bridge`, `thread`.
- **Lifecycle**: `active | superseded | archived`. Old notes consolidated into newer syntheses transition to `superseded` with bidirectional `supersedes` / `superseded_by` links and remain inspectable via `include_deleted=True`.
- **Immutable source identities**: stored citations resolve via `source_key` (`zotero:<key>` or `local:<path>`), automatically reflecting Zotero Better BibTeX `cite_key` renames without corrupting node revision history.

### Sleep-time `TendEngine` (`tending.py`)
Memory consolidation runs out-of-band instead of interrupting sessions:
1. Triggered automatically by `wrap_session` (`/wrap`), `rai refresh` (over recently updated source cards), or manually via `tend_memory(action="analyze")`.
2. Sends the thesis and open questions, overlapping active `K*` nodes, active decisions (including the writer's exact words) and, for wrap or manual runs with an episode, that episode to `[models].summarising` (`prompts/tend_plan.md`); refresh runs send refreshed card summaries and related nodes instead.
3. Writes a structured `TendPlan` (`create_node`, `revise_node`, `consolidate_nodes`, `ask_writer` operations `T1`, `T2`…) to `.rai/pending_tend.json`. The planner can propose note operations, but a possible writer decision can only be raised as `ask_writer`; it cannot write a decision.
4. Surfaces pending count in the next `<pending_tend_plan>` briefing block and applies or skips operations **only on explicit writer approval** (`tend_memory` / `/tend` / `rai tend`).

---

## 5. Provenance boundary and Context-First prompts

### Typed `ToolResult` & XML `ContextCompiler`
- MCP tools that return structured JSON use `ToolResult[T]`; text-view tools return plain strings. The structured envelope is:
  ```json
  {
    "provenance": {
      "origin": "writer_prose | writer_record | project_spec | primary_source_excerpt | pipeline_summary | agent_memory | external_candidate | harness",
      "epistemic_status": "authoritative | verified_quote | unverified | orientation_only | synthesis | superseded",
      "voice": "writer | source_author | pipeline_model | research_agent | external",
      "source_key": "...",
      "model_stage": "...",
      "warning": "..."
    },
    "data": { ... },
    "warnings": []
  }
  ```
- `ContextCompiler` (`brief.py`) compiles `.rai/brief.md` (strictly well-formed XML bounded to `~3,000` tokens). Its main blocks are `<how_to_read>`, `<writer_thesis>`, `<open_questions>`, `<draft_map>`, `<library_inventory>`, `<writer_reading_log>`, `<state>`, `<writer_notes>`, `<working_memory>`, `<unresolved_objections>`, `<questions_for_writer>`, `<pending_tend_plan>`, `<writer_decisions>`, `<last_episode>` and `<where_to_look>`. Blocks carrying writer or source material carry provenance attributes; harness text such as `how_to_read` and `state` uses `origin="harness"`.

### Context-First Prompt Contract (`src/rai/prompts/*.md`, `PROMPT_VERSION = "5"`)
Every pipeline and deep-reading prompt begins with three explicit structural sections:
1. `<pipeline_context>`: explains the concrete workflow stage, caller, and downstream consumer.
2. `<domain_glossary>`: defines project-specific terms (`block`, `unit`, `card`, `project note`, `source_key`, `cite_key`, `episode`, `KnowledgeNode`, etc.) unambiguously before asking for work.
3. `<epistemic_boundary>`: instructs the model to respect source grounding, preserve uncertainty, and distinguish primary claims from orientation/external text.

---

## 6. Agent topology (`Option 1`) and internal `deep_read`

Instead of juggling a separate OpenCode reader subagent, v2 runs only **two primary OpenCode agents** (`opencode.jsonc` denies `subagent: *`):

- **`peer`** (`mode: primary`, `model: [models].research`, default):
  - Read/write access to `reports/plans/**`, `reports/research/**`, and candidate additions the writer has answered about, but instructed to write reports and add candidates only when the writer explicitly asks, agrees or answers. Read/write access to `K*` working memory (`save_note`, `save_notes`, `revise_note`, `set_note_status`, `tend_memory`), likewise gated by the writer's request or approval; asks before editing `project.md`.
  - Denied `edit drafts/**` (last `edit` rule) and `rai_raise_objections`.
  - Instructed to remain in the library + working memory unless explicitly asked to search outside (`websearch`, `papers_search_papers`, `trace_citations`).
- **`critic`** (`mode: primary`, `model: [models].sparring`):
  - Full adversarial draft critique: raises objections (`rai_raise_objections`), logs writer resolutions, runs web/paper/candidate checks for counter-evidence, and writes feedback only in `reports/feedback/**` when the writer asks or agrees.
  - Read-only over durable `K*` notes (`rai_read_note`, `rai_search_notes`, `rai_read_notes`); may record only its own session episode via `wrap_session`; denied `save_note`/`revise_note`/`tend_memory`/`update_claim` and denied `edit drafts/**`.
- **Internal `deep_read` (`src/rai/deep_read.py`, MCP `rai_deep_read`)**:
  - Accessible to both `peer` and `critic`.
  - Invokes `[models].reading` (`chat_json(..., stage="reading", load_prompt("deep_read"))`) inside the MCP process.
  - Handles **both**:
    1. **Indexed library sources** (`cite_key` / `source_id`): gathers TOC + requested section / targeted passage hits / opening blocks, synthesises claims & relevant passages, automatically verifies every candidate quotation through `verify_quote`, drops unverified quotes with warnings, and returns a `ToolResult` labelled `pipeline_summary` (the summary and claims are the reading model's own words), with each verified passage tagged individually as `primary_source_excerpt`.
    2. **External candidates** (`C*` ID, DOI, or URL): delegates to the library path if `in_library` is already set; otherwise calls `read_candidate`, automatically selects top-matching sections via `read_candidate_section` when `read_depth` returns a long profile, verifies verbatim quotes against the inspected excerpts, and returns `ToolResult` (`external_candidate`, `epistemic_status="unverified"`).

### Slash commands
Four focused OpenCode commands ship in `.opencode/commands/`:
- `/wrap`: records unlogged commitments, calls `wrap_session` (which logs an episode `K*` node and stages `TendEngine` proposals), and asks briefly if anything else should be captured.
- `/remember`: asks Peer to mine the conversation for durable working knowledge, search first for duplicates, and propose one to five notes marked as the writer's idea or Peer's synthesis; only the notes the writer keeps are saved.
- `/tend`: inspects `.rai/pending_tend.json` via `tend_memory`, presents proposed consolidations/revisions clearly, and applies only what the writer approves.
- `/check-claims`: walks `unchecked` claims, and claims marked for re-check, in a draft file using library search + `read_location` / `deep_read` + `verify_quote`, and updates them via `update_claim`.

---

## 7. SQLite schema (`store.py`)

`library.db` stores strictly rebuildable indexes and derived tables:

| Table | Purpose |
| --- | --- |
| `sources` | Item identity (`key` as `source_key`), bibliography metadata, cite key, DOI/URL, status (`ok`, extraction problems or `metadata_only`), source role |
| `source_identifiers` | Every identifier a source is known by, as `refs.ref_key` values (`doi:`, `openalex:`, `isbn:`, URL), for candidate/library matching |
| `blocks` | Reading-order extracted blocks (`heading`, `paragraph`, `quote`, `table`, `footnote`) and locations |
| `chunks`, `chunks_fts`, `chunks_vec` | Text retrieval chunks (~300–800 tokens), FTS5 index, and embedding vectors |
| `writer_annotations`, `writer_annotations_fts` | The writer's Zotero highlights, margin comments and child notes, with resolved block locations |
| `references_out` | Footnote and bibliography entries parsed from each source, with their best library/candidate match |
| `units` | Cached per-unit reading JSON keyed by `(source_id, unit_no)`; prompt version and model decide reuse |
| `notes` | Metadata, hashes, and staleness tracking for cards, project notes, corpus/manuscript maps and chapter notes |
| `knowledge_nodes`, `knowledge_nodes_fts`, `knowledge_nodes_vec` | Derived searchable index rebuilt deterministically from `.rai/ledger/knowledge.jsonl` |
| `meta` | Active embedding configuration for text and knowledge vectors (`embed_*`, `kn_embed_*`) |

---

## 8. Module layout (`src/rai/`)

| Module | Responsibility |
| --- | --- |
| `config.py` | Built-in defaults, one `rai.toml` loader, project/global env handling, `ModelRef` parsing, `PROMPT_VERSION = "5"` |
| `refs.py` | Canonical DOI/OpenAlex/ISBN/URL reference keys shared by candidates and memory; ISBN-10/13 validation and conversion |
| `logs.py` | Rotating project log files and quiet HTTP client logging |
| `provenance.py` | `Origin`, `EpistemicStatus`, `VoiceOwner`, `Provenance`, `ToolResult[T]`, XML helpers |
| `llm.py` | OpenCode Go HTTP client, transient-failure retries with backoff and a 600 s per-call deadline, read timeouts reported rather than retried, per-model response_format memoization, defensive JSON extraction, invalid-JSON retry |
| `cli.py` | Typer CLI (`new`, `doctor`, `config`, `sync`, `ingest`, `cards`, `map`, `manuscript`, `brief`, `refresh`, `tend`, `status`, `check`, `show`, `inspect`, `note`, `wrap`, `refs`, `audit`, `open`, `selftest`, `serve`) |
| `server.py` | FastMCP stdio server exposing reading, search, memory and candidate tools; structured results use `ToolResult` envelopes |
| `deep_read.py` | Internal `[models].reading` synthesis engine for library sources and long external candidates |
| `memory.py` | Two-plane append-only stores (`CommitmentsStore`, `KnowledgeStore`) + hybrid SQLite search index |
| `tending.py` | `TendEngine`, `TendPlan` staging in `.rai/pending_tend.json`, explicit approval execution |
| `brief.py` | Deterministic XML `ContextCompiler` writing `.rai/brief.md` |
| `zotero.py` | Read-only Zotero local desktop API & Better BibTeX key resolution |
| `ingest.py` | Zotero and `sources-local/` ingestion, metadata-only records for Zotero items without attachments, source-role detection, Zotero annotation capture, re-embedding |
| `extract.py` | CPU Docling / PyMuPDF / ebooklib / trafilatura extractors |
| `chunk.py` | Chunking for vector retrieval & larger units for reading pipelines |
| `embed.py` | Ollama embedding client |
| `store.py` | SQLite schema and queries for sources, source identifiers, blocks, chunks, annotations, references and notes |
| `search.py` | Hybrid RRF search, location parser (`p.`, `ch. para`, headings, `toc`), `read_location` |
| `verify.py` | Verbatim, elided, & RapidFuzz quote verifier |
| `cards.py` | Canonical JSON card & project note builders + Markdown renderers; `has_card` excludes writer notes and metadata-only sources |
| `corpus_map.py` | Single-pass or scikit-learn clustered corpus map builder (JSON + rendered view) |
| `manuscript.py` | Pandoc-based Markdown/Typst draft parser with regex fallback, canonical JSON chapter/manuscript maps, claims sync |
| `candidates.py` | OpenAlex/Unpaywall/arXiv candidate fetching, citation-graph snowballing (`trace_citations`), section extraction, bibliographic metadata capture, readable `reading-list.md` rendering |
| `references.py` | Local citation graph parsed from the library's own footnotes and bibliographies |
| `notes.py` | Read-only formatted views for `read_notes` MCP tool and `rai show` CLI |
| `memory_render.py` | One-way Markdown view of notes and decisions in `reports/memory/` |
| `pairings.py` | Deterministic co-citation graph across notes, claims, and reports |
| `check.py` | CLI quote-verification auditor over cards, reports, and active `K*` nodes |
| `audit.py` | Provenance and note-integrity audit behind `rai audit` |
| `render.py` | Project template renderer (`opencode.jsonc`, agent frontmatter, hook) and three-way `rai sync` |
| `status.py` | Project health diagnostics (staleness, OCR flags, unverified evidence, tend backlog) |
| `refresh_plan.py` | The rebuild-and-cost plan behind `rai refresh --dry-run` |
| `opencode_sessions.py` | OpenCode's session list and export through its CLI (never its database): an inferred current session, recovery turns, sessions that ended without `/wrap` |
| `wrap_recover.py` | Recover a `/wrap`-less session from a transcript; queue apparent commitments as questions |
| `usage.py` | The tool-usage log and its per-session summary for `rai status` |
| `jsonc.py` | JSON-with-comments parser for `opencode.jsonc` |

---

## Project state

rai writes its generated OpenCode files into the project and keeps derived state
under `.rai/`. The generated project `.gitignore` ignores `.rai/*` except
`.rai/ledger/`; the ledger is the durable canonical history, and the rest is derived
state or a cache that rai can rebuild.

## Provenance classes (what the README tells users as who said what)

Every structured tool result declares an `origin`, `epistemic_status` and `voice`.
Briefing blocks that carry writer or source material declare the same provenance;
deterministic harness text is not attributed to the writer or a source.

- `writer_prose` / `writer_record` (`authoritative`, `voice=writer`): `project.md`,
  `drafts/`, decisions `D*`, the reading log, candidate decisions, dispositions of
  objections, and notes the writer authored. Zotero annotations are the writer's
  record, but a highlight's text is the source's wording they marked; only their
  comments and notes are their own words.
- `project_spec` (`authoritative`, `voice=writer`): `project.md` content supplied to
  relevance, corpus-map and manuscript-map prompts.
- `harness`: deterministic instructions and state compiled by rai itself, not a
  claim by the writer, a source or a model.
- `primary_source_excerpt` (`verified_quote` / `unverified`, `voice=source_author`):
  primary text from `read_location` and `verify_quote`. A `deep_read` result as a whole
  is a `pipeline_summary`; each of its passages is tagged individually and only those
  marked verified are the source's own words.
- `pipeline_summary` (`orientation_only`, `voice=pipeline_model`): cards, project
  notes, corpus map, chapter notes, manuscript map. Signposts only.
- `agent_memory` (`synthesis`, `voice=research_agent`): `K*` working notes the agents
  authored (including ones the writer has reviewed but not adopted), session episodes,
  pending tend operations, and the Critic's objections.
- `external_candidate` (`unverified`, `voice=external`): candidate records (`C*`),
  open-access web/paper reads and external `deep_read` findings until ingested.
  A candidate record is a prior assessment, not memory: it records what an earlier
  session read and concluded. Re-read the work before discussing its content or
  using it as evidence. A candidate is recorded only when the writer answers:
  `shortlisted`, `maybe` or `dismissed`. The assessment is the agent's; the status
  and note are the writer's one-step decision.

The README's five ideas map onto the design as: preparing the library before
questions (ingest, cards and the hybrid index); the fixed-size briefing
(`ContextCompiler`); "nothing is remembered unless it is recorded" (append-only
ledgers written only through rai's own tools and commands: explicit commitments,
automatic draft claim anchors, `rai note`/`rai tend`, and `/wrap`); keeping the
writer's words, the sources' words and a model's reading apart
(the provenance boundary above); and a fixed set of agent actions (Peer and Critic
with their explicit permissions). Canonical JSON inside `.rai/` keeps Markdown to
one-way views.

---

## Briefing and prompt caching

The briefing is loaded through OpenCode's `instructions` setting, and rai rebuilds
`.rai/brief.md` after every recording tool (decisions, objections, reading status,
candidate decisions, claims and notes), as well as after `wrap_session` and
`apply_tend_plan`.

OpenCode re-reads instruction files every turn, not only at the start of a session
(checked on OpenCode 2.3.2: a note saved in one turn was quoted from the briefing by
the agent in the next turn of the same session). So those rebuilds reach the agent
within the session, which is the intent, and they stay.

The cost is that a changed briefing invalidates prompt caching for the next turn.
That is accepted: memory writes are a handful per session, so each costs one
uncached turn. A rebuild that changes nothing leaves the prompt identical and costs
nothing, because the briefing is deterministic. This only holds while it stays so:
**the briefing must contain nothing per-call** (timestamps, usage counts, "N minutes
ago", anything that asks OpenCode); its only clock use is date-granular note recency,
which is stable within a day. For the same reason nothing that asks OpenCode for its sessions
(the usage summary, the unwrapped-session report) may run inside `status.compute` or
`brief.py`, which run in the MCP server; they belong to `rai status` and `rai open`.

---

## Recovering sessions that ended without `/wrap`

No session-summary episode is created if the writer closes the terminal without
`/wrap`; records made during the session still stand.
`rai wrap --from-session <id|latest>` recovers one straight from OpenCode, and
`rai wrap --from-file transcript.json [--session ID]` from a file: JSON (a list, or
`{"messages": [...]}`), JSON lines of `{"role": "user" | "assistant", "text" |
"content": ...}`, or the output of `opencode session export <id>`. The summarising
model drafts the title, what was discussed, the understandings (each attributed to
the writer or the agent) and where it stopped (`prompts/wrap_recover.md`); the
episode is recorded with `author=pipeline`, `recorded_by=wrap_recover` and the session
id, so it is never labelled as the writer's or the agent's own account. A
session already recorded on an episode (active or superseded) is refused. A session
explicitly named with `--from-session ID` that ran `/wrap` is also refused, unless
`--force` is given; `latest` and `--from-file` do not use that bypass.

Apparent commitments are never recorded. Each one the model points at must be
quoted verbatim from a *writer* turn (a quote that is not found there, or that
comes from an agent turn, is discarded), and becomes a pending `ask_writer`
question in the tend plan that quotes the writer's own words. An understanding
attributed to the writer needs a verbatim quote too, or it is recorded as of unknown
authorship. The writer answers in conversation, and only then is anything recorded.

`rai status` lists recent sessions (30 days, the 10 most recent not already recorded)
that ended without `/wrap` and were not slight (at least two writer turns or 200
characters), and `rai open` mentions how many from the cache alone. Each export's
verdict is cached in `.rai/opencode_sessions.json` and redone only when the session's
`updated` time changes.

## How OpenCode stores sessions

Established on OpenCode 2.3.2 (Debian 13); do not re-derive these, and do not depend
on what they leave open.

- **Storage.** All sessions of all projects live in one SQLite database,
  `~/.local/share/opencode/opencode.db` (WAL mode), with internal, versioned tables
  (`session_v2`, `session_message`, `session_part`). There are no per-session files.
  rai **never reads this database**, and nothing in rai may shell out to `sqlite3`
  (it is not installed on the writer's machine). Sessions are read only through
  `opencode session list --format json` and `opencode session export <id>`
  (`opencode_sessions.py`).
- **`session list --format json`** gives objects with `id`, `title`, `updated`,
  `created`, `projectId` and `directory`. **`session export <id>`** prints one object
  with `info` and `messages`: a `user` message has `text`; an `assistant` message has
  `content`, a list of text items (a string `text`) and tool-call items (a `name`;
  rai's tools carry the `rai_` prefix); other types (`agent-switched`, `idle`,
  `system`) are ignored. Still open, and handled defensively: whether times are epoch
  seconds, milliseconds or ISO strings (all three are accepted), the exact `type` of
  text and tool items (told apart by their keys), and whether `export` ever prints
  anything but the JSON object (JSON is read from the first `{` or `[`).
- **Process model.** The rai MCP server is spawned by OpenCode's *background service*,
  not by the interactive client. The client has `OPENCODE_SESSION_ID` in its
  environment; the server does not, and has no other session-identifying variable.
  The agent does not know its session id either (asked, it answers `UNKNOWN`). One
  server process can serve more than one session.
- **Linking after the fact.** So rai cannot learn the calling session while a tool
  runs, and `wrap_session` does not try: the lookup is **never made from inside an MCP
  tool call**, because OpenCode's service may not answer `session list` while it waits
  for that call to finish (observed on OpenCode 2.3.2 as a 20-second stall on every
  `/wrap`). An episode is recorded with the `session` the caller gave, normally none.
  The next time `rai status`, `rai open` or `rai wrap --from-session` runs, rai links
  each recent unlinked episode to the OpenCode session whose window (from 60 s before
  its creation to 120 s after its last update) holds the episode's creation time, the
  most recently created if several do (`link_unrecorded_episodes`). The link is a
  `link_session` ledger event, marked `session_inferred`; authorship is untouched. A
  session already linked to another episode is not reused, unless that episode is
  superseded by this one (a re-wrap). **Known limitation:** two sessions open at once in
  the same project directory (Peer and Critic in two terminals) can overlap in time and
  be confused, which is documented, not engineered around.
- **First use.** On the first command after starting OpenCode, `opencode mcp list` may
  say "No MCP servers configured"; about 20 seconds later all servers show as
  connected. That is the background service starting, not a fault.

## Tool-usage log

Every MCP tool call appends a line to `.rai/logs/tools.jsonl`: the tool's name, the
time, the server process id and, for `read_notes`, which view; never arguments or
results. `rai status` summarises it with the memory ledger.

The process id is **not** a session (see above: one server serves several sessions),
so it is logged but never counted as one. `usage_summary` instead asks OpenCode for
this project's sessions once and attributes each call to the session whose window
(from 60 s before its creation to 120 s after its last update) holds it, the most
recently created if windows overlap; calls outside every window are `unattributed`
and left out of per-session figures. If OpenCode cannot be asked, sessions are
estimated: a gap of more than 30 minutes in the log starts a new one, and the output
says "sessions estimated from gaps in activity". Because it asks OpenCode, the summary
runs only in `rai status`.

CLI runs log to `.rai/logs/rai.log`, the MCP server to `server.log`, and the
post-commit hook's Python logs to `hook.log`; each rotates at 5 MB with three
backups. The hook's command output goes to `hook.out`, kept separate from the
rotating handler and not rotated. `RAI_LOG_NAME` overrides the file name, and the hook sets it
inline for its own commands. Overlapping hook runs can still contend for
`hook.log`; runs are rare, and the two commands inside one hook run sequentially.

---

## MCP timeouts

A broad `deep_read` makes one reading-model call per chosen chapter (up to
`[limits] deep_read_max_units`, default 3, each up to `unit_max_tokens`), run
concurrently up to `[limits] unit_read_workers` at once. Observed on a six-unit
book: **63 s** called directly and
**95 s** through OpenCode, and it succeeded, so OpenCode's effective execution limit
with no setting is at least 95 s; its true default is not stated anywhere we found.

OpenCode's config schema has a global `mcp.timeout.{startup,catalog,execution}` and a
per-server `mcp.servers.<name>.timeout.{startup,catalog,execution}`, all integers in
milliseconds. The older integer forms (`mcp.servers.<name>.timeout`,
`experimental.mcp_timeout`) are deprecated. The generated `opencode.jsonc` now sets,
for the `rai` server only:

```jsonc
"timeout": { "startup": 120000, "execution": 900000 }
```

Fifteen minutes of `execution` covers `deep_read` and most `refresh_card` calls; if one
still times out no work is lost, since `build_card` commits each unit reading as it
goes and a rerun resumes. Two minutes of `startup` allows for `uv run` resolving the
environment on a cold start. `zotero` and `papers` are unchanged. `rai sync` delivers
this to projects whose file is as rai last wrote it; a hand-edited `opencode.jsonc`
gets `opencode.jsonc.rai-new` beside it. This exact file was not loaded by OpenCode
when it was written: `rai selftest --agents` is the acceptance check, and if OpenCode
rejects the per-server object the same object can move to the global `mcp.timeout`.
