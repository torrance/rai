# DESIGN.md: how rai works

This document describes the clean-slate v2 architecture of **rai** (Research AI) for technical readers, maintainers, and power users who want an exact mental model without reverse-engineering every module.

## 30-second overview

rai is a local research harness for long-form non-fiction. It:

1. Extracts sources from read-only Zotero local API storage or `sources-local/` into location-addressable text blocks.
2. Embeds overlapping chunks into SQLite (FTS5 keyword search + sqlite-vec / NumPy vector search merged by Reciprocal Rank Fusion).
3. Runs structured **Context-First** LLM pipelines (`PROMPT_VERSION = "5"`) storing **canonical JSON** state for source cards, project relevance notes, corpus maps, chapter notes, claims, and manuscript maps (rendering Markdown only as one-way human views).
4. Organises durable memory across **two explicit planes** (`CommitmentsStore` for authoritative writer state + `KnowledgeStore` for unified episodic/semantic graph nodes) with automated sleep-time analysis staged by `TendEngine` for explicit writer approval.
5. Enforces a typed **provenance boundary** (`Provenance` + `ToolResult[T]` envelopes on structured MCP responses; compiled XML attributes in `.rai/brief.md`).
6. Serves two primary OpenCode agents (**Peer** and **Critic**), keeping raw reading bounded inside an internal `deep_read` MCP tool (`[models].reading`) with automatic quotation verification and zero prose generation.

---

## 1. Three-layer separation

```text
┌──────────────────────────────────────────────────────────────────────┐
│ 1. Harness (rai/ — external to every project)                        │
│    CLI (Typer), pipelines, prompts (v5), provenance, templates       │
└───────────────────────────────┬──────────────────────────────────────┘
                                │ reads / compiles / serves
┌───────────────────────────────▼──────────────────────────────────────┐
│ 2. Writer's Project (../<project-name>/)                             │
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

Because projects live outside the harness folder (`Path.cwd() / name` or `--path`), the harness repository tracks no writer projects or ad-hoc review artifacts. Writers can also place `config.local.toml` and `.env` in their local writing directory (parent workspace) or inside an individual project folder, taking precedence over files inside `rai/` so the shared harness clone stays completely clean.

---

## 2. Core invariants & technologies

| Layer / Component | Responsibility | Guarantee |
| --- | --- | --- |
| **PyMuPDF & CPU Docling** | PDF/EPUB/HTML block extraction | Printed page labels preserved; `needs_ocr` / `low_text` quality gates (no silent OCR guessing) |
| **Pandoc + Typst fallback** | Draft AST & claim extraction | Exact paragraph indexing + cited key tracking into the claims ledger & `.rai/citations.json` |
| **Hybrid retrieval** | `search_passages` & `search_knowledge` | SQLite FTS5 + sqlite-vec/NumPy fused via `1 / (60 + rank)` |
| **`verify_quote`** | Exact, elided, & RapidFuzz quote check | Normalizes NFKC/hyphens/dashes; returns `exact | near | elsewhere | not_found` |
| **Typed `Provenance`** | `provenance.py` (`Origin`, `EpistemicStatus`, `VoiceOwner`) | Separates writer commitments, primary excerpts, pipeline orientation, agent synthesis, and external candidates |
| **Hardened `llm.py`** | Structured JSON extraction/synthesis | Defensive JSON cleanup + Pydantic validation with automatic schema-repair retry |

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
Append-only JSONL recording **writer-authoritative** state (`origin="writer_record"`, `epistemic_status="authoritative"`, `voice="writer"` unless an un-resolved Critic objection):
- **Objections (`O*`)**: `open | will_address | answered | dismissed`, with `draft_changed_since` staleness detection. Raised by Critic (`agent_memory` synthesis until disposed by writer via `resolve_objection`).
- **Decisions (`D*`)**: writer choices in their own words (`record_decision` / `revoke_decision`).
- **Writer reading log**: `not read | skimmed | read | studied` per `source_key`. Strictly writer-only; agents have no reading status.
- **Candidate queue (`C*`)**: proposed works (`proposed | shortlisted | dismissed`).

### Plane 2: `KnowledgeStore` (`.rai/ledger/knowledge.jsonl` + SQLite `knowledge_nodes*`)
Unified **episodic + semantic graph** (`K*` IDs) capturing durable `agent_memory`:
- **Kinds**: `episode` (session `/wrap` record with `discussed`, `understandings`, `left_off`, `reports`, linked `notes`), `concept_note`, `tension`, `source_bridge`, `thread`.
- **Lifecycle**: `active | superseded | archived`. Old notes consolidated into newer syntheses transition to `superseded` with bidirectional `supersedes` / `superseded_by` links and remain inspectable via `include_deleted=True`.
- **Immutable source identities**: stored citations resolve via `source_key` (`zotero:<key>` or `local:<path>`), automatically reflecting Zotero Better BibTeX `cite_key` renames without corrupting node revision history.

### Sleep-time `TendEngine` (`tending.py`)
Memory consolidation runs out-of-band instead of interrupting sessions:
1. Triggered automatically by `wrap_session` (`/wrap`), `rai refresh` (over recently updated source cards), or manually via `tend_memory(action="analyze")`.
2. Sends overlapping active `K*` nodes, latest episode/card summaries, and active decisions to `[models].summarising` (`prompts/tend_plan.md`).
3. Writes a structured `TendPlan` (`create_node`, `revise_node`, `consolidate_nodes`, `ask_writer` operations `T1`, `T2`…; the planner never sees the writer's words, so it can ask but never record a decision) to `.rai/pending_tend.json`.
4. Surfaces pending count in the next `<pending_tend_plan>` briefing block and applies or skips operations **only on explicit writer approval** (`tend_memory` / `/tend` / `rai tend`).

---

## 5. Provenance boundary and Context-First prompts

### Typed `ToolResult` & XML `ContextCompiler`
- Every structured MCP tool returns `ToolResult[T]` JSON:
  ```json
  {
    "provenance": {
      "origin": "writer_record | primary_source_excerpt | pipeline_summary | agent_memory | external_candidate",
      "epistemic_status": "authoritative | verified_quote | unverified | orientation_only | synthesis",
      "voice": "writer | source_author | pipeline_model | research_agent | external",
      "source_key": "...",
      "model_stage": "...",
      "warning": "..."
    },
    "data": { ... },
    "warnings": []
  }
  ```
- `ContextCompiler` (`brief.py`) compiles `.rai/brief.md` (strictly well-formed XML bounded to `~3,000` tokens) wrapping `<writer_thesis>`, `<draft_map>`, `<library_inventory>`, `<writer_reading_log>`, `<state>`, `<working_memory>`, `<pending_tend_plan>`, and `<where_to_look>` in matching epistemic attributes.

### Context-First Prompt Contract (`src/rai/prompts/*.md`, `PROMPT_VERSION = "5"`)
Every pipeline and deep-reading prompt begins with three explicit structural sections:
1. `<pipeline_context>`: explains the concrete workflow stage, caller, and downstream consumer.
2. `<domain_glossary>`: defines project-specific terms (`block`, `unit`, `card`, `project note`, `source_key`, `cite_key`, `episode`, `KnowledgeNode`, etc.) unambiguously before asking for work.
3. `<epistemic_boundary>`: instructs the model to respect source grounding, preserve uncertainty, and distinguish primary claims from orientation/external text.

---

## 6. Agent topology (`Option 1`) and internal `deep_read`

Instead of juggling a separate OpenCode reader subagent, v2 runs only **two primary OpenCode agents** (`opencode.jsonc` denies `subagent: *`):

- **`peer`** (`mode: primary`, `model: [models].research`, default):
  - Full read/write access to `reports/plans/**`, `reports/research/**`, and candidate proposals; read/write access to `K*` working memory (`save_note`, `save_notes`, `revise_note`, `set_note_status`, `tend_memory`); asks before editing `project.md`.
  - Denied `edit drafts/**` (last `edit` rule) and `rai_raise_objections`.
  - Instructed to remain in the library + working memory unless explicitly asked to search outside (`websearch`, `papers_search_papers`).
- **`critic`** (`mode: primary`, `model: [models].sparring`):
  - Full adversarial draft critique: raises objections (`rai_raise_objections`), logs writer resolutions, runs web/paper/candidate checks for counter-evidence, and saves feedback only in `reports/feedback/**`.
  - Read-only over `K*` working memory (`rai_read_note`, `rai_search_notes`, `rai_read_notes`); denied `save_note`/`revise_note`/`tend_memory`/`update_claim` and denied `edit drafts/**`.
- **Internal `deep_read` (`src/rai/deep_read.py`, MCP `rai_deep_read`)**:
  - Accessible to both `peer` and `critic`.
  - Invokes `[models].reading` (`chat_json(..., stage="reading", load_prompt("deep_read"))`) inside the MCP process.
  - Handles **both**:
    1. **Indexed library sources** (`cite_key` / `source_id`): gathers TOC + requested section / targeted passage hits / opening blocks, synthesises claims & relevant passages, automatically verifies every candidate quotation through `verify_quote`, drops unverified quotes with warnings, and returns a `ToolResult` labelled `pipeline_summary` (the summary and claims are the reading model's own words), with each verified passage tagged individually as `primary_source_excerpt`.
    2. **External candidates** (`C*` ID, DOI, or URL): delegates to the library path if `in_library` is already set; otherwise calls `read_candidate`, automatically selects top-matching sections via `read_candidate_section` when `read_depth` returns a long profile, verifies verbatim quotes against the inspected excerpts, and returns `ToolResult` (`external_candidate`, `epistemic_status="unverified"`).

### Slash commands
Three focused OpenCode commands ship in `.opencode/commands/`:
- `/wrap`: records unlogged commitments, calls `wrap_session` (which logs an episode `K*` node and stages `TendEngine` proposals), and asks briefly if anything else should be captured.
- `/tend`: inspects `.rai/pending_tend.json` via `tend_memory`, presents proposed consolidations/revisions clearly, and applies only what the writer approves.
- `/check-claims`: walks `unchecked` claims in a draft file using library search + `read_location` / `deep_read` + `verify_quote` and updates claims via `update_claim`.

---

## 7. SQLite schema (`store.py`)

`library.db` stores strictly rebuildable indexes and derived tables:

| Table | Purpose |
| --- | --- |
| `sources` | Item identity (`key` as `source_key`), bibliography metadata, cite key, DOI/URL, extraction status |
| `blocks` | Reading-order extracted blocks (`heading`, `para`, `quote`, `table`, `footnote`) and locations |
| `chunks`, `chunks_fts`, `chunks_vec` | Retrieval chunks (~300–800 tokens), FTS5 index, and embedding vectors |
| `units` | Cached per-unit reading JSON keyed by `(source_id, unit_index, prompt_version, model)` |
| `notes` | Metadata, hashes, and staleness tracking for cards, project notes, corpus/manuscript maps |
| `knowledge_nodes`, `knowledge_nodes_fts`, `knowledge_nodes_vec` | Derived searchable index rebuilt deterministically from `.rai/ledger/knowledge.jsonl` |
| `meta` | Schema version (`SCHEMA_VERSION`) and active embedding configuration |

---

## 8. Module layout (`src/rai/`)

| Module | Responsibility |
| --- | --- |
| `config.py` | Layered TOML/env config loading, `ModelRef` parsing, `PROMPT_VERSION = "5"` |
| `provenance.py` | `Origin`, `EpistemicStatus`, `VoiceOwner`, `Provenance`, `ToolResult[T]`, XML helpers |
| `llm.py` | Ollama / OpenCode Go HTTP client, defensive JSON extraction, schema-repair retry |
| `cli.py` | Typer CLI (`new`, `doctor`, `config`, `sync`, `ingest`, `cards`, `map`, `manuscript`, `brief`, `refresh`, `tend`, `status`, `check`, `show`, `inspect`, `open`, `selftest`, `serve`) |
| `server.py` | FastMCP stdio server exposing all tools wrapped in typed `ToolResult` envelopes |
| `deep_read.py` | Internal `[models].reading` synthesis engine for library sources and long external candidates |
| `memory.py` | Two-plane append-only stores (`CommitmentsStore`, `KnowledgeStore`) + hybrid SQLite search index |
| `tending.py` | `TendEngine`, `TendPlan` staging in `.rai/pending_tend.json`, explicit approval execution |
| `brief.py` | Deterministic XML `ContextCompiler` writing `.rai/brief.md` |
| `zotero.py` | Read-only Zotero local desktop API & Better BibTeX key resolution |
| `extract.py` | CPU Docling / PyMuPDF / ebooklib / trafilatura extractors |
| `chunk.py` | Chunking for vector retrieval & larger units for reading pipelines |
| `embed.py` | Ollama / OpenCode Go embedding client |
| `store.py` | SQLite schema, migrations, block/source/chunk queries |
| `search.py` | Hybrid RRF search, location parser (`p.`, `ch. para`, headings, `toc`), `read_location` |
| `verify.py` | Verbatim, elided, & RapidFuzz quote verifier |
| `cards.py` | Canonical JSON card & project note builders + Markdown renderers |
| `corpus_map.py` | Single-pass or scikit-learn clustered corpus map builder (JSON + rendered view) |
| `manuscript.py` | Pandoc / Typst draft parser, canonical JSON chapter/manuscript maps, claims sync |
| `candidates.py` | OpenAlex/Unpaywall/arXiv candidate fetching, citation-graph snowballing (`trace_citations`), section extraction, `reading-list.md` rendering |
| `notes.py` | Read-only formatted views for `read_notes` MCP tool and `rai show` CLI |
| `pairings.py` | Deterministic co-citation graph across notes, claims, and reports |
| `check.py` | CLI quote-verification auditor over cards, reports, and active `K*` nodes |
| `render.py` | Project template renderer (`opencode.jsonc`, agent frontmatter, hook) and three-way `rai sync` |
| `status.py` | Project health diagnostics (staleness, OCR flags, unverified evidence, tend backlog) |
| `jsonc.py` | JSON-with-comments parser for `opencode.jsonc` |

---

## Open item: does OpenCode re-read the briefing mid-session? (unverified)

The briefing is loaded through OpenCode's `instructions` setting, and rai rebuilds
`.rai/brief.md` after tools such as `save_note`, `record_decision` and
`wrap_session`. Whether OpenCode re-reads an instruction file during a session has
not been verified. If it does not, those rebuilds are invisible until the next
session; if it does, each rebuild invalidates prompt caching.

To find out: start a session, call `save_note` with a distinctive title, then ask
the agent to quote the line of its briefing that lists that note. If it cannot,
stop rebuilding the briefing from the MCP tools (keep it in `rai open`, which
always rebuilds) and rely on `read_notes("brief")`; record the finding here.

---

## Recovering sessions that ended without `/wrap`

Nothing from a session survives if the writer closes the terminal without `/wrap`.
`rai wrap --from-file transcript.json [--session ID]` recovers one from a
transcript: JSON (a list, or `{"messages": [...]}`) or JSON lines of
`{"role": "user" | "assistant", "text" | "content": ...}`. The summarising model
drafts the title, what was discussed, the understandings (each attributed to the
writer or the agent) and where it stopped (`prompts/wrap_recover.md`); the episode
is recorded with `author=pipeline`, `recorded_by=wrap_recover` and the session id,
so it is never labelled as the writer's or the agent's own account.

Apparent commitments are never recorded. Each one the model points at must be
quoted verbatim from a *writer* turn (a quote that is not found there, or that
comes from an agent turn, is discarded), and becomes a pending `ask_writer`
question in the tend plan that quotes the writer's own words. The writer answers in
conversation, and only then is anything recorded.

### Spike: how OpenCode stores sessions (not done)

The review asks three things to be checked against a real OpenCode 2 install, which
was not available when this was written, so none of it has been verified and nothing
here depends on the answers:

1. Where OpenCode stores session transcripts locally, and in what format. Look under
   `~/.local/share/opencode/` and the OpenCode documentation.
2. Whether the agent can obtain its own session id (ask it in a session; check
   whether it is in the environment of MCP server processes). If it can, `/wrap`
   should pass it as `session` to `wrap_session`, which already stores it.
3. Whether there is a command such as `opencode export` that dumps a session.

If transcripts turn out to be readable, add `rai wrap --from-session <id|latest>`
that converts that format into the `{role, text}` turns above and calls
`recover_session`, and have `rai status` report sessions newer than the last
episode that have no wrap. Both need the format from (1), so they are not built.

---

## `deep_read` and OpenCode's tool timeout (unverified)

A broad `deep_read` makes one reading-model call per chosen chapter (up to
`[limits] deep_read_max_units`, default 3, each up to `unit_max_tokens`, with
thinking on). The calls run concurrently, so the wall time is roughly that of the
slowest one, not the sum, but a slow model on three 40,000-token chapters can still
take minutes.

OpenCode applies a timeout to MCP tool calls. Its default and the setting that
changes it for the `rai` server were not checked against a real install, and rai's
generated `opencode.jsonc` does not set one. If `deep_read` is cut off in practice,
raise the timeout for the `rai` MCP server in `opencode.jsonc` (and `render.py`, so
`rai sync` keeps it), or lower `deep_read_max_units` / `deep_read_max_tokens`.
