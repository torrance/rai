# DESIGN.md: how rai works

This document describes the clean-slate v2 architecture of **rai** (Research AI) for technical readers, maintainers, and power users who want an exact mental model without reverse-engineering every module.

## 30-second overview

rai is a local research harness for long-form non-fiction. It:

1. Extracts sources from read-only Zotero local API storage or `sources-local/` into location-addressable text blocks.
2. Embeds overlapping chunks into SQLite (FTS5 keyword search + sqlite-vec / NumPy vector search merged by Reciprocal Rank Fusion).
3. Runs structured **Context-First** LLM pipelines (`PROMPT_VERSION = "5"`) storing **canonical JSON** state for source cards, project relevance notes, corpus maps (Markdown is only a one-way human view). Drafts use a deterministic section index with zero LLM calls.
4. Keeps every past conversation word for word in a git-tracked history, indexes it with search embeddings, writes validated per-session digests as an index, and keeps writer records in an append-only commitments ledger.
5. Enforces a typed **provenance boundary** (`Provenance` + `ToolResult[T]` envelopes on structured MCP responses; compiled XML attributes in `.rai/brief.md`, snapshotted to `.rai/brief-frozen.md` on open).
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
                                │ stdio MCP + instructions (.rai/brief-frozen.md)
┌───────────────────────────────▼──────────────────────────────────────┐
│ 3. OpenCode 2 Runtime                                                │
│    Primary agents: peer ([agents].peer) | critic ([agents].critic)   │
│    Subagents: disabled globally                                      │
│    MCP servers: rai (with internal deep_read on reading), zotero, papers│
└──────────────────────────────────────────────────────────────────────┘
```

The harness checkout and writer projects are independent: rai can be installed anywhere, and a project can live anywhere. The harness repository tracks no writer project files or ad-hoc review artifacts. Each project has one `rai.toml`; settings it omits use rai's built-in defaults. Secrets are read from the shell, then the project's `.env`, then `${XDG_CONFIG_HOME:-$HOME/.config}/rai/env`; the harness checkout is never searched for secrets.

---

## 2. Core invariants & technologies

| Layer / Component | Responsibility | Guarantee |
| --- | --- | --- |
| **PyMuPDF, Docling & EbookLib** | PDF/EPUB/HTML block extraction | Printed page labels preserved for PDFs; EPUBs walk the body as leaf block elements, so `<p>` and calibre/Kobo `<div>` paragraphs extract identically, with the TOC seeding chapter paths; Docling runs on the installed PyTorch backend (CPU by default on Linux/Windows, MPS on Apple Silicon; CUDA or a ROCm family group optional); `needs_ocr` / `low_text` quality gates (no silent OCR guessing) |
| **Metadata-only sources** | Zotero items with no file attachment | `status=metadata_only`: bibliographic record, reading status and the writer's Zotero notes only; no blocks, chunks or card. A file attachment that is missing on disk remains a skip, so text is never silently discarded. |
| **Pandoc-based Markdown/Typst parser** | Draft AST & section/citation indexing | Exact paragraph indexing + cited key tracking into `.rai/manuscript/<id>.json` & `.rai/citations.json` (headings, line/para ranges, opening text from the raw draft, zero LLM calls); regex fallback when Pandoc is unavailable |
| **Hybrid retrieval** | `search_passages` & `search_history` | SQLite FTS5 + sqlite-vec/NumPy fused with Reciprocal Rank Fusion (`1 / (60 + rank + 1)` for 1-based ranks) |
| **`verify_quote`** | Exact, elided, & RapidFuzz quote check | Normalizes NFKC/hyphens/dashes; returns `exact | near | elsewhere | not_found` |
| **Typed `Provenance`** | `provenance.py` (`Origin`, `EpistemicStatus`, `VoiceOwner`) | Separates writer prose and records, project specs, primary excerpts, pipeline orientation, agent synthesis, external candidates and harness text |
| **Provider layer (`providers.py`)** | Transport for rai's own model calls | `opencode-go`, `opencode` (Console), `commandcode` (Command Code Provider API, `/chat/completions` models only, ZDR always on) and `ollama` behind one `Provider` interface: endpoint, credentials, headers, model list and embeddings. OpenAI chat payloads and retries stay in `llm.py`; batching and normalisation stay in `embed.py` |
| **Hardened `llm.py`** | Structured JSON extraction/synthesis | Provider-resolved OpenAI-compatible chat; defensive JSON cleanup + invalid-JSON retry; transient transport errors and HTTP 408/409/425/429/500/502/503/504 retried with backoff and a 10 s connect timeout; one `_post` waits up to 600 s for a reply, stops scheduling retries after its 900 s deadline, and reports a read timeout rather than retrying it; a model that rejects response_format is remembered and later calls ask for JSON in the prompt; Pydantic validation, where present, is done by the caller |

Rai's own chat stages (`reading`, `summarising`) and `embedding` each name a `provider/model` (or a bare Ollama name); see "Model providers and agent models" below. Docling's PyTorch backend is a local install choice: `uv` dependency groups install the default build (CPU on Linux/Windows, MPS on Apple Silicon), or the CUDA build explicitly. ROCm is split into `rocm-gfx10`, `rocm-gfx11`, `rocm-gfx12` and `rocm-gfx9` so an install carries only its GPU family's device code. At runtime `DOCLING_DEVICE` can force a device.

---

## 3. Canonical JSON vs. one-way Markdown renders

v2 eliminates Markdown-as-database round-tripping:

- **Canonical truth** lives in `.rai/cards/<cite_key>.json`, `.rai/sources/<cite_key>.json`, `.rai/corpus/map.json`, `.rai/manuscript/<id>.json` (deterministic section index), the append-only ledgers and history under `.rai/ledger/`, and SQLite `library.db` for derived indexes.
- **`staleness`** compares source hashes, stage model identifiers (`provider/model`, so moving a stage to another provider invalidates its artefacts), per-artefact prompt version (a hash of just the prompts that artefact is built from, `llm.ARTEFACT_PROMPTS`; the global `PROMPT_VERSION` is a manual "rebuild everything" epoch), and upstream JSON hashes directly. Chat agent models are not staleness inputs: they only affect generated OpenCode files.
- **Model-only deferral:** routine rebuild paths (`refresh`, bulk `cards` and bare/background `history digest`) defer artefacts whose *only* stale reason is a `reading`/`summarising` model change, and rebuild everything else. Cards/notes classify via `cards.partition_model_only` against their per-module model-changed reason; digests via the candidate `model_stale` field; maps via their own reason constant. An embedding-model change is an input change, not deferrable. Escapes: `refresh --all-stale`, `history digest --all-stale`, `cards --all` (and `--notes-only --all`), plain `rai map`, named targets, and the MCP refresh tools. Maps defer only on their own model-only reason, with no feeding subset rebuilt in the same pass and the map present.
- **Markdown renders** (`.rai/cards/<cite_key>.md`, `.rai/sources/<cite_key>.md`, `.rai/corpus/map.md`, `reports/reading-list.md`, etc.) are strictly derived views for human reading or MCP string display—never parsed back into state.

---

## 4. Conversation history, index, digests and links

Rai keeps the conversation itself as the record. There is **no notes plane**: no `K*` graph, no tending planner, no session episodes and no note-writing or note-management tools (`save_note`, `save_notes`, `revise_note`, `search_notes`, `set_note_status`, `tend_memory`, `wrap_session`). `read_notes` remains as a read-only view.

### Storage

```text
.rai/ledger/history/sessions.jsonl     # session index: handle <-> OpenCode id (append-only)
.rai/ledger/history/S1.jsonl           # turns of S1, one JSON object per line (append-only*)
.rai/ledger/history/S2.jsonl
.rai/ledger/history/forgotten.jsonl    # tombstones written by `rai history forget`
.rai/history_digests/S1.json           # derived: digest of S1 (not tracked)
library.db: history_turns, history_turns_fts, history_turns_vec,
            history_digest_rows, history_digest_fts, history_digest_vec,
            history_links       # derived index
```

\* A turn file is append-only. The single exception is `rai history forget`, which blanks the text and tool record of named turns in place.

`sessions.jsonl` records `{"event": "add", "handle": "S14", "opencode_id": "ses_...", "created": ..., "title": ..., "ts": ...}`. Handles are assigned oldest first and never reused. A turn has `turn`, `ts`, `ts_estimated`, `speaker` (`writer`, `peer`, `critic`, `agent`, `tool`), `text`, an optional `tool` record, and `forgotten`. There is one current format; `rai history sync` reports sessions with old tool records, and each is rebuilt one at a time with `rai history sync --reparse SESSION`.

A tool record has `name`, `called_by`, `status`, `args`, `args_chars`, `args_clipped`, `result`, `result_chars`, `result_clipped`, `error`, `error_chars`, `error_clipped` and `truncated_by_opencode`. Arguments, results and errors are clipped at 24,000, 64,000 and 8,000 characters and a `[clipped: N chars]` marker is appended, so the stored string is slightly longer than the nominal cap. `*_chars` is the length of the text rai received before its own clipping; when `truncated_by_opencode` is true, OpenCode had already cut the result, so the original tool output may be larger. `truncated_by_opencode` comes from OpenCode's own metadata, not from rai's cap.

### Ingestion

Turns are read only through `opencode session export`, never from OpenCode's database. `rai.opencode_sessions` wraps `session list` and `session export`; ingestion lives in `history.py`.

- A cache in `.rai/history_ingest.json` stores each session's `updated` time, so only changed sessions are exported.
- New sessions are exported oldest first by `created`, so handles follow time order.
- The export is the whole session each time; only turns past the stored count are appended. If the stored turns are no longer a prefix, ingestion reports a mismatch instead of rewriting; `rai history sync --reparse S14` is the repair path.
- Sessions with no writer turn are skipped.
- If a session is exported while a tool call is still running, a later completed export changes that turn; ingestion reports a mismatch and asks for `--reparse`. The export is the whole session, and a tool call is expected to be terminal when ingested.
- `rai history forget` appends a tombstone, blanks the named turns and their tool records, deletes the session's digest and updates the index. Ingestion and reparse re-apply the tombstone, so text or tool output cannot return from a later export.

### Derived search index

`history_index.py` builds SQLite tables from the ledger:

- Writer and agent turns are indexed for keyword and semantic search. Tool turns are keyword-searchable through their compact one-line text but never embedded; the full tool record is not indexed.
- Long turns are split at paragraph breaks into parts of at most 1,500 characters; search results are de-duplicated by `(session, turn)`.
- Only sessions whose turn file signature (`size:mtime_ns`) changed are re-read; within one, only new or changed parts are rewritten.
- Forgotten turns are deleted from the index.
- An embedding failure is a warning; keyword search keeps working. Changing the embedding model is reported until `rai reembed` rebuilds every vector; nothing resets automatically.

`read_history` returns a tool turn with compact metadata: name, caller, status, received sizes and clipping flags. A failed call's compact text begins with `[failed]` and a short error; the full error is part of the payload. `include_tool_output=True` adds the stored arguments, result and error, but only when the selected turns contain one tool turn; with several, all tool turns stay compact and the result carries a warning. The CLI exposes the same option as `rai history show --tool-output`. Full tool payloads are retrieved by turn, not searched. The one-tool-turn rule prevents multiplying payloads across a range; the MCP wrapper also caps the whole response at the shared byte budget, trimming whole turns and returning `truncated`/`next_from_turn`. In the MCP view every turn is bounded before the byte trimmer runs: a turn in a range is clipped to a preview (3,000 bytes; 8,000 for the writer's own turns) ending with the exact call to read it alone, and a single turn (`from_turn == to_turn`) returns its exact text paged by `char_offset` (`output.slice_page`), so the trimmer does not empty a page in normal cases. A selected tool payload is clipped to 8,000 bytes per field by the index and to 4,000 per field in the MCP view, and marked `tool_output_truncated`; the stored record's own 24,000/64,000/8,000-character field limits still apply at ingestion.

Storing tool payloads makes turn files larger. Readers that only need counts, dates or writer text (`history_sessions`, `digest_candidates`, `sync_links`, `_last_turn_ts`) still read the turn files; `_last_turn_ts` tail-reads and falls back to the whole file only when the last turn is larger than its tail window. `stale_tool_sessions` scans every session on `rai history sync` to detect records from before the current format. At the current scale this is acceptable; adding more full-turn readers would not be.

### Digests

A digest is a model's index entry for one session, written by `history_digest.py` with `prompts/history_digest.md`. It is derived and disposable.

- A session is digested when its last turn is old enough (15 minutes for `rai refresh` and a bare `rai history digest`; no wait for the job `rai open` spawns), has real writer input (at least two writer turns or 200 writer characters), and has no current digest or its digest is behind, or its prompt version or model changed. Candidates carry `model_stale` when the model is the *only* reason; routine/background runs defer those (filter before the per-run cap) and `--all-stale` rewrites them.
- The transcript is rendered with numbered turns and split into parts if needed (120,000 characters). The model returns a fixed JSON object: title, summary, topics, sources, writer positions, agent proposals, open threads, and where the session left off.
- Output is validated against the turns before it is stored. Writer-position quotes must be verbatim from a writer turn and at most 40 words; proposals must point at agent turns; every turn reference must exist. Records made (`D4`, `O12`, ...) are found by code in the structured results of successful creating tools, not by the model; an explicitly failed entry (`ok: false`) and a non-JSON result with no readable id are ignored. A failed tool turn's compact line begins with `[failed]`, and the digest prompt says not to treat it as a read.
- The digest file records `covers_through_turn`, `prompt_version`, `model` and `generated_at`. It is an index, never a record. `read_history` returns it only when it covers the session's last turn; otherwise `digest` is null and `digest_note` gives the range for the last turns.

### Links

`sync_links` matches each commitments event that carries a `writer_utterance` (decisions, revocations, reading status, objection dispositions, candidate decisions and library judgements) against writer turns within 24 hours, using `rapidfuzz.fuzz.partial_ratio`; the best score at 90 or above is kept. The result is one row per linked event in `history_links`. It is derived and rebuilt each time, unless a session cannot be read: then it is left untouched and the caller gets a warning. `links_for` returns the newest link per record; `link_for` exposes one record's newest as `"S14 T32"`.

### When things happen

| When | What runs |
| --- | --- |
| `rai open`, before OpenCode starts | Ingest up to 5 changed sessions (keywords only, no embeddings), rebuild the briefing, spawn the background job |
| Background job (`rai history digest`, detached) | Ingest anything remaining, embed new turns, write digests for sessions needing one (missing/behind/prompt-stale/invalid; model-only stale digests deferred unless `--all-stale`; no quiet window when started by `rai open`), recompute links, rebuild the briefing |
| `rai status` | Ingest (no digests). Report history state |
| `rai refresh` | Ingest, deterministic draft index update, changed-only rebuild of cards/notes/corpus map (model-only stale artefacts deferred and reported; `--all-stale` includes them), then the background job in the foreground |
| Post-commit hook | Runs `rai manuscript` (deterministic section index + citations, no LLM calls) and `rai brief` |

### Briefing

The briefing is still a bounded XML document, but its history material is:

- `<recent_sessions>`: the last three sessions, newest first, digested or not. Digested sessions carry their title and where they left off; pending ones say so and give the `read_history` range for their last turns. Dates are the session's end.
- `<possibly_unrecorded>`: at most three things the writer said plainly (`firmness: decided`) in the newest session, only when its digest covers every turn, that no writer record links to within ±3 turns.
- `<writer_decisions>`: each decision with its `date` and `said_in` when a link exists.

## 5. Provenance boundary and Context-First prompts

### Typed `ToolResult` & XML `ContextCompiler`
- MCP tools that return structured JSON use `ToolResult[T]`; text-view tools return plain strings. The structured envelope is:
  ```json
  {
    "provenance": {
      "origin": "writer_prose | writer_record | project_spec | primary_source_excerpt | pipeline_summary | agent_memory | external_candidate | conversation_history | history_digest | harness",
      "epistemic_status": "authoritative | verified_quote | unverified | orientation_only | synthesis | historical",
      "voice": "writer | source_author | pipeline_model | research_agent | external | mixed",
      "source_key": "...",
      "model_stage": "...",
      "warning": "..."
    },
    "data": { ... },
    "warnings": []
  }
  ```
- `ContextCompiler` (`brief.py`) compiles `.rai/brief.md` (live; strictly well-formed XML bounded to `~3,000` tokens); `rai open` and `rai brief --freeze` snapshot it to `.rai/brief-frozen.md` (seeded once when missing). Its main blocks are `<how_to_read>`, `<writer_thesis>`, `<open_questions>`, `<project_notes>`, `<draft_map>`, `<library_inventory>`, `<writer_reading_log>`, `<state>`, `<unresolved_objections>`, `<writer_decisions>`, `<recent_sessions>`, `<possibly_unrecorded>` and `<where_to_look>` (`<project_notes>` carries every non-empty `project.md` section other than `Thesis`, `Open questions`, and `Outline`). Blocks carrying writer or source material carry provenance attributes; harness text such as `how_to_read` and `state` uses `origin="harness"`. When `<library_inventory>` is a `pipeline_summary` block because it carries model prose, its deterministic nested `<inventory>` is `origin="harness"`; when there is no model prose, the outer block is `origin="harness"` and the inner inventory carries no provenance attribute. The root `<session_briefing>` carries a date-granular `today` attribute for author blocks.
- OpenCode cuts a tool result at 51,200 UTF-8 bytes. `output.py` sets `MAX_TOOL_OUTPUT_BYTES = 40_000` and `MAX_TOOL_OUTPUT_TOKENS = 9_000` as the *serialized result* ceilings, leaving room for the envelope and OpenCode metadata. The agent-facing paged reads use lower caps (`AGENT_MAX_BYTES = 20_000`, `AGENT_MAX_TOKENS = 4_000`, threaded only from the MCP server): `read_location` text, `search_passages`, candidate reads/sections, the `read_notes`/`read_card` text views, and the list/history views bounded in `server.py`. `locate.read_location` itself has no fixed token clamp except its explicit `toc` branch (which caps at `MAX_TOOL_OUTPUT_TOKENS`): the MCP server caps agent reads at `AGENT_MAX_TOKENS`, while targeted `deep_read` context reads pass `limits.unit_max_tokens` (default 40,000) with a derived byte budget (`max(MAX_TOOL_OUTPUT_BYTES, unit_max_tokens * 4)`); broad search-hit/opening fallback reads use fixed 8,000/10,000 token budgets and share the derived `max_bytes`, while `_toc` uses `MAX_TOOL_OUTPUT_TOKENS` with the default internal 40 KB byte budget. The serialized `deep_read` result still stays within 40 KB. `read_location` defaults to `radius=0` (exact) and includes `coverage` (mode, requested, start/end paragraph or page, total, truncated, clamped); start/end reflect the shown paragraph span (including wider `radius` context), while `total_paras` is included only when the shown paragraph blocks remain within the resolved section (and always means that section's total, not the requested subrange length). Impossible ranges return a bounds error naming the section's bounds, never a search substitute. `read_location` clips section/requested/notice/error strings with UTF-8-safe `output.clamp_bytes` and reserves 4,000 bytes for citation/title/range/coverage/resume_at/next. The TOC fill is counted in emitted JSON bytes (`outline(..., max_bytes=...)`, agent cap threaded from the server), keeping its level-first shape within the cap. Continuation is one convention with per-data cursors: an exact `next` call for paged reads (built by `output.next_call`, falling back to plain-words cursors past 1,000 bytes), with `offset` for ranked lists and candidate blocks, `seq:A-B` and source-range resume for positional text and `deep_read` passage paging, `char_offset` footers for rendered strings (`output.page_text`, lossless), and `from_turn`/`next_from_turn` for history (`char_offset` also pages a single history turn). Exceptions: candidate profile/full-text truncation and broad unit `deep_read` calls keep prose `next` hints, recording tools have no continuation, and a clip-consumed last block is truncated with neither. Search paging derives its candidate pool from the page `limit` (and `per_source_limit` branch) only, so pages are stable provided both are unchanged between pages. In text paging an oversized first block is clip-consumed (its tail is not retrievable through that tool; read a narrower location) and later oversized blocks are deferred to the next page. `_wrap_result` remains a warning-only backstop at the internal ceiling; each touched builder enforces the agent cap (`search_passages` relies on its page limit plus snippet/comment clips rather than a hard serialized bound) and tests assert serialized sizes. Accepted under the 90% rule: `read_location` title/citation clipping uses UTF-8-safe `output.clamp_bytes` and applies to internal callers too; candidate profiles show at most 1,000 tokens each of introduction and conclusion for agent reads (works over 4,000 tokens return as profiles; `deep_read` internals keep the config value); `search_history`/`list_sessions` are capped without offsets (narrow with `since`/`until`). The CLI `rai show` keeps the full unclipped note views.

### Context-First Prompt Contract (`src/rai/prompts/*.md`, `PROMPT_VERSION = "5"`)
Every pipeline and deep-reading prompt begins with three explicit structural sections:
1. `<pipeline_context>`: explains the concrete workflow stage, caller, and downstream consumer.
2. `<domain_glossary>`: defines project-specific terms (`block`, `unit`, `card`, `project note`, `source_key`, `cite_key`, `turn`, `session`, etc.) unambiguously before asking for work.
3. `<epistemic_boundary>`: instructs the model to respect source grounding, preserve uncertainty, and distinguish primary claims from orientation/external text. (The digest prompt states the same boundaries under `<rules>`.)

---

## 6. Agent topology (`Option 1`) and internal `deep_read`

Instead of juggling a separate OpenCode reader subagent, v2 runs only **two primary OpenCode agents** (`opencode.jsonc` denies `subagent: *`):

- **`peer`** (`mode: primary`, `model: [agents].peer`, default):
  - Read/write access to `reports/plans/**`, `reports/research/**`, and candidate additions the writer has answered about, but instructed to write reports and add candidates only when the writer explicitly asks, agrees or answers. Can search and read the conversation history (`list_sessions`, `search_history`, `read_history`); asks before editing `project.md`.
  - Denied `edit drafts/**` (last `edit` rule) and `rai_raise_objections`.
  - Instructed to remain in the library and the conversation history unless explicitly asked to search outside (`websearch`, `papers_search_papers`, `trace_citations`).
- **`critic`** (`mode: primary`, `model: [agents].critic`):
  - Full adversarial draft critique: raises objections (`rai_raise_objections`), logs writer resolutions, runs web/paper/candidate checks for counter-evidence, and writes feedback only in `reports/feedback/**` when the writer asks or agrees.
  - Reads the writer's records and the conversation history (`read_notes`, `list_sessions`, `search_history`, `read_history`), and records the writer's decisions, objection dispositions, reading status, candidate decisions and library-match judgements when they state them; denied `edit drafts/**`.
- **Internal `deep_read` (`src/rai/deep_read.py`, MCP `rai_deep_read`)**:
  - Accessible to both `peer` and `critic`.
  - Invokes `[models].reading` (`chat_json(..., stage="reading", load_prompt(...))` with `deep_read.md` or `deep_read_passages.md`) inside the MCP process.
  - Handles **both**:
    1. **Indexed library sources** (`cite_key` / `source_id`): canonical sections come from `heading_path` runs (so TOC and section resolution include chapters that have no `<hN>` block); chaptered blocks without a `heading_path` are labelled as exact `seq:` ranges rather than internal spine `ch. N` numbers, and chapter lookup prefers the shallowest chapter-like heading level when back-matter headings repeat a chapter number. A targeted location is read exactly (`radius=0`) at up to `unit_max_tokens` of internal context, reports `coverage`/`read_depth` truthfully, and an impossible location returns a bounds error without calling the reading model or falling back to search. Synthesises claims & relevant passages; targeted and unit reads verify candidate quotations through `verify_quote(..., restrict_span=...)` with block seqs restricted to the shown excerpt (broad non-unit reads leave `restrict_span` unset), drops unverified quotes with warnings, and returns a `ToolResult` labelled `pipeline_summary`. Claims are model reading: `location_resolves` only says the claimed location exists; `evidence_verified` is true only when evidence matches the raw supplied excerpt verbatim ignoring case/whitespace differences (excluding synthetic markers), otherwise it is unverified model commentary; only passages with `verified=True` are rai-verified source wording.
    2. **External candidates** (`C*` ID, DOI, or URL): delegates to the library path if `in_library` is already set (threading `passage_only`/`max_passages`); otherwise calls `read_candidate`, selects sections via `read_candidate_section` (a warning names available headings when an explicit location matches none), verifies quotes against the raw inspected excerpts (ignoring case/whitespace), and returns `ToolResult` (`external_candidate`, `epistemic_status="unverified"`). Candidate passages verified=True match only the inspected excerpt; candidate claims have `location_resolves=False`.
  - **TOC rule:** the compact TOC is kept only for non-passage-only broad reads with no explicit location/section (library unit reads/no-card fallback and auto-selected candidates). Targeted reads and every `passage_only` read omit the TOC from prompt and payload and zero its totals. The deep-read TOC itself is filled by level within a fixed 4 KB / 60-entry orientation budget and carries paragraph counts when available; the full bounded outline remains available from `read_location("toc")`.
  - **Payload & passage paging:** the serialized result is bounded at 40 KB. Synthesis keeps `DEEP_READ_MAX_PASSAGES = 8`; `passage_only=True` uses the passage schema/prompt, filters to verified non-empty-quote passages, defaults to 30 (max 100) passages, and orders/groups by verified block `seq`. `_bound_deep_read_payload` sorts/groups, trims whole block groups, preserves `passages_truncated`, and invokes the continuation callback before warnings/final budget enforcement; targeted library reads get an exact source-range `next` call (preserving mode/effective cap) covering the original requested end and capped by the earliest dropped group when a multi-block quote overlaps one, while candidate/broad-unit reads get prose/`skipped_units` guidance. Source-range paging partitions requested source ranges; it does not guarantee the reading model identified every relevant sentence.

### Slash commands

No slash commands currently ship in `.opencode/commands/` (sessions have no
wrap or tidy-up ceremony). Rai keeps the whole conversation; a background
digest indexes it afterwards.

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
| `notes` | Artefact metadata: hashes and staleness tracking for cards, project notes and the corpus map |
| `history_turns`, `history_turns_fts`, `history_turns_vec` | Derived index over `.rai/ledger/history/*.jsonl`; tool turns are keyword-only |
| `history_digest_rows`, `history_digest_fts`, `history_digest_vec` | Derived index over `.rai/history_digests/*.json` |
| `history_links` | Derived pointers from writer records to turns |
| `meta` | Active embedding configuration for text and history vectors (`embed_*`, `hist_embed_*`) |

---

## 8. Module layout (`src/rai/`)

| Module | Responsibility |
| --- | --- |
| `config.py` | Built-in defaults, one `rai.toml` loader, project/global env handling, internal/agent `ModelRef` parsing, `PROMPT_VERSION = "5"` |
| `refs.py` | Canonical DOI/OpenAlex/ISBN/URL reference keys shared by candidates and records; ISBN-10/13 validation and conversion |
| `logs.py` | Rotating project log files and quiet HTTP client logging |
| `provenance.py` | `Origin`, `EpistemicStatus`, `VoiceOwner`, `Provenance`, `ToolResult[T]`, XML helpers |
| `progress.py` | Pipeline terminal progress: section headings, indented per-item completion lines, quiet-period heartbeat with current activity and elapsed time; callable fallback for plain `say` callbacks |
| `providers.py` | Provider registry and transport adapters for rai's own model calls: OpenCode Go, OpenCode Console, Command Code and Ollama; chat and embedding capabilities, credentials, model lists, shared OpenCode key, pooled `httpx.Client` instances for bulk vs. interactive embeddings |
| `llm.py` | Provider-resolved OpenAI-compatible chat over a pooled `httpx.Client`, transient-failure retries with backoff, a 600 s read timeout and a 900 s per-call deadline, read timeouts reported rather than retried, `finish_reason='length'` truncation diagnostics, per-model response_format memoization, defensive JSON extraction, invalid-JSON retry |
| `cli.py` | Typer CLI (`new`, `doctor`, `config`, `sync`, `ingest`, `cards`, `map`, `manuscript`, `brief`, `refresh`, `status`, `check`, `show`, `inspect`, `history`, `refs`, `audit`, `open`, `selftest`, `serve`) |
| `server.py` | FastMCP stdio server exposing reading, search, history and candidate tools; structured results use `ToolResult` envelopes, bounded at the internal ceiling with paged reads at the agent caps |
| `output.py` | Shared 40,000-byte internal tool-output ceiling plus 20,000-byte/4,000-token agent caps, text clipping, lossless paging (`page_text`), exact-call rendering (`next_call`), serialized `ToolResult` measurement, and unified JSON payload byte-budgeting (`bound_json_lists`, `bound_tool_payload`) |
| `io_utils.py` | Atomic text/JSON writes, JSON reading, thread-safe `(mtime_ns, size, ino)`-cached crash-safe JSONL reader/appender, and shared text clipping |
| `deep_read.py` | Internal `[models].reading` synthesis/extraction engine for library sources and long external candidates; canonical coverage, claim flags, passage-only source-range paging, and bounded payload trim |
| `memory.py` | The append-only commitments ledger (`CommitmentsStore`) and its shared helpers |
| `brief.py` | Deterministic XML `ContextCompiler` writing live `.rai/brief.md` and freezing `.rai/brief-frozen.md`; reading-progress denominator excludes `role='writer_notes'` sources |
| `zotero.py` | Read-only Zotero local desktop API & Better BibTeX key resolution |
| `reembed.py` | Recompute every stored vector from its text after an embedding-model change |
| `ingest.py` | Zotero and `sources-local/` ingestion, metadata-only records for Zotero items without attachments, source-role detection, Zotero annotation capture, re-embedding |
| `extract.py` | Docling / PyMuPDF / EbookLib / BeautifulSoup / trafilatura extractors; Docling's `DocumentConverter` is cached per outline-hierarchy mode (`enabled=False`/`True`, inferred when the PDF outline has at least two levels; flat or absent outlines leave headings flat); the EPUB walker uses leaf block elements and TOC chapter titles |
| `chunk.py` | Chunking for vector retrieval & larger units for reading pipelines |
| `embed.py` | Embedding facade: batching, timeouts, normalisation and dimension checks, delegated to the configured provider (Ollama today) |
| `store.py` | SQLite schema and queries for sources, source identifiers, blocks, chunks, annotations, references and notes |
| `search.py` | Hybrid vector + FTS5 RRF search (`search`, `search_with_status`, `fts_query`) |
| `locate.py` | Canonical section index from `heading_path` (`_source_sections` cached on `Store` by `(block_count, max_seq)` and cleared on source writes/deletes); location parser (`p.`, `ch. para` filtered in SQL, headings, `seq:`, `toc`) with bounds/clamping; coverage-bearing `read_location` and bounded `outline` |
| `verify.py` | Verbatim, elided, & RapidFuzz quote verifier; optional block-seq range and restricted-span matching for `deep_read` |
| `cards.py` | Canonical JSON card & project note builders via global unit-read/combine/relevance stage maps + Markdown renderers; `cite_key`-independent `card_content_hash` for project-note staleness; `has_card` excludes writer notes and metadata-only sources; `read_card` returns the full rendered string (the server pages it) |
| `corpus_map.py` | Single-pass or scikit-learn clustered corpus map builder (JSON + rendered view), running uncached `corpus_theme` calls in parallel via `map_model_calls` with deterministic theme ordering |
| `manuscript.py` | Pandoc-based Markdown/Typst draft parser with regex fallback, deterministic section index (line/para ranges, citations, opening text from the raw draft), `citations.json` aggregated from cached draft indexes |
| `scholarly_api.py` | OpenAlex, Unpaywall, and arXiv HTTP clients, work summarization, secret redaction, and embedded reference extraction |
| `candidates.py` | Candidate caching, reading, profiling (`HTML > 400` words), library entity matching, citation-graph snowballing (`trace_citations`), `reading-list.md` rendering, and payload bounding via `output.py` |
| `references.py` | Local citation graph parsed from the library's own footnotes and bibliographies |
| `notes.py` | Read-only formatted views for the `read_notes` MCP tool and `rai show` CLI, including one-candidate detail and `limit` footers |
| `history.py` | The conversation ledger: session handles, append-only turn files, ingestion and forgetting |
| `history_index.py` | Derived turn/digest search index, history tools and record links |
| `history_digest.py` | Background digest job, transcript rendering and digest validation |
| `check.py` | CLI quote-verification auditor over reports and source cards (exits 1 when any quotation is `not_found` or `cannot check`) |
| `audit.py` | Provenance audit behind `rai audit`, with each record's turn link |
| `render.py` | Project template renderer (`opencode.jsonc`, agent frontmatter, hook) and three-way `rai sync`; writes the `[agents]` model refs |
| `status.py` | Project health diagnostics (staleness, OCR flags, history state) |
| `refresh_plan.py` | The rebuild-and-cost plan behind `rai refresh --dry-run` |
| `opencode_sessions.py` | OpenCode's session list/export and model catalogue through its CLI (never its database) |
| `usage.py` | The tool-usage log and its per-session summary for `rai status` |
| `jsonc.py` | JSON-with-comments parser for `opencode.jsonc` |

---

## Model providers and agent models

Rai resolves `[models]` itself. A reference is `provider/model`, and a bare name means
Ollama. `providers.py` is the only module that knows endpoints and credentials:

- `opencode-go`: OpenCode Go, the subscription gateway.
- `opencode`: OpenCode Console, the pay-as-you-go gateway.
- `commandcode`: Command Code's Provider API (`https://api.commandcode.ai/provider/v1`).
- `ollama`: the configured Ollama host.

Both OpenCode adapters share `OPENCODE_API_KEY` (falling back to
`OPENCODE_GO_API_KEY`); the provider name chooses which plan is billed. Command Code
uses `COMMANDCODE_API_KEY` (falling back to `CMD_API_KEY`) and is chat-only here.
Key resolution lives in `Provider.api_key`, driven by each provider's `key_envs`
(empty for Ollama, which returns `""`).
`Provider.supports_chat` and `supports_embed` describe what rai's adapter can
do: OpenCode and Command Code are chat-only here, Ollama does both. `[models] embedding` can only use a
provider whose adapter implements `embed` (`supports_embed`); today that is Ollama.
OpenCode's APIs also expose embedding endpoints; adding that adapter is a later
change.

Command Code is a multi-format gateway, so rai supports only its OpenAI-compatible
subset: `CommandCodeProvider` serves `/chat/completions`, and its model-list parsing
drops catalog entries that state endpoints but not that route (Claude models serve
Anthropic `/messages` only and are excluded, so `rai doctor` flags them;
the list still cannot prove plan entitlement). Every Command Code request carries
`x-cmd-zdr: 1`: routing is confined to zero-retention upstreams and fails
`422 cmd_zdr_no_providers` when none is available, which `llm.py` classifies apart
from `response_format` rejection (one `_is_zdr_no_providers` predicate at the
classification, memoisation and hint sites) so a ZDR refusal never burns a
model's schema support. A gated 403 hint explains `upgrade_required` (the Go plan
has no Provider API access).

Changing `[models] reading` or `summarising` does not force a wholesale
rebuild: routine paths defer model-only stale artefacts (see the
"Model-only deferral" bullet above).

`[agents] peer` and `[agents] critic` are opaque OpenCode references: any
`provider/model[#variant]` OpenCode can reach, including third-party providers and
model IDs with extra slashes. Rai never calls these models itself. `render.py` writes
the full reference into the agent frontmatter and Peer's base reference into the
root `opencode.jsonc` model (OpenCode's root model does not retain a variant). Peer
remains the starting agent. When run in a project with OpenCode 2 available,
`rai doctor` validates both references against `opencode models`; otherwise it notes
that the check was skipped. Agent models are not staleness inputs.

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
  `drafts/`, the writer's own notes in `sources-local/` (`role: writer_notes`),
  decisions `D*`, the reading log, candidate decisions and dispositions of
  objections. Zotero annotations are the writer's record, but a highlight's text
  is the source's wording they marked; only their comments and notes are their
  own words.
- `project_spec` (`authoritative`, `voice=writer`): `project.md` content supplied to
  relevance and corpus-map prompts (all non-empty sections except `Outline`).
- `harness`: deterministic instructions and state compiled by rai itself, not a
  claim by the writer, a source or a model.
- `primary_source_excerpt` (`verified_quote` / `unverified`, `voice=source_author`):
  primary text from `read_location` and `verify_quote` (except `sources-local/`
  files marked `role: writer_notes`, which are the writer's prose). A library
  `deep_read` result as a whole is a `pipeline_summary`; an external-candidate
  `deep_read` result is `external_candidate`. Each passage is tagged individually
  and only those marked verified are the source's own words (for candidates, only
  in the inspected excerpt).
- `pipeline_summary` (`orientation_only`, `voice=pipeline_model`): cards, project
  notes and corpus map. Signposts only. The rendered corpus map says in its
  own text that it is a model's reading; `draft_index` is deterministic harness
  metadata plus writer opening text from the raw draft (`origin="harness"`).
- `agent_memory` (`synthesis`, `voice=research_agent`): an AI agent's words:
  objections and candidate assessments.
- `conversation_history` (`historical`, `voice=mixed`): turns from earlier
  conversations. Each hit carries its own speaker and date.
- `history_digest` (`orientation_only`, `voice=pipeline_model`): a model's summary
  of a past session, used as an index into the turns.
- `external_candidate` (`unverified`, `voice=external`): candidate records (`C*`),
  open-access web/paper reads and external `deep_read` findings until ingested.
  A candidate record is a prior assessment, not a reading of the work: it records what an earlier
  session read and concluded. Re-read the work before discussing its content or
  using it as evidence. A candidate is recorded only when the writer answers:
  `shortlisted`, `maybe` or `dismissed`. The assessment is the agent's; the status
  and note are the writer's one-step decision.

The README's five ideas map onto the design as: preparing the library before
questions (ingest, cards and the hybrid index); the fixed-size briefing
(`ContextCompiler`) plus the searchable history; "everything you say is kept;
only your records are authoritative" (the conversation ledger plus the
append-only commitments ledger); keeping the writer's words, the sources' words
and a model's reading apart (the provenance boundary above); and a fixed set of
agent actions (Peer and Critic with their explicit permissions). Canonical JSON
inside `.rai/` keeps Markdown to one-way views.

---

## Briefing and prompt caching

rai maintains two briefing files:

- `.rai/brief.md` is the **live** briefing, rebuilt after every recording tool
  (decisions, objections, reading status, candidate decisions, library-match
  judgements and candidate saves), after the background history job, after
  draft commits (`.githooks/post-commit`), on `rai refresh`, `rai brief` and
  `rai open`, and after history reparse/forget.
  Agents can read it on demand with `read_notes("brief")`.
- `.rai/brief-frozen.md` is the **frozen session snapshot** loaded through
  OpenCode's `instructions` setting. It is copied atomically from `.rai/brief.md`
  only on `rai open` (before spawning the background history job), on explicit
  `rai brief --freeze`, or on first-run seeding in `build_brief()` when the
  frozen file does not yet exist.

Because OpenCode re-reads instruction files every turn (checked on OpenCode
2.3.2), pointing `instructions` at `.rai/brief-frozen.md` keeps prompt caching
warm across the entire session even when recordings, the background digest,
`post-commit`, or `rai refresh` update `.rai/brief.md`. In-session recordings
remain visible in the conversation itself, and agents are instructed to call
`read_notes("brief")` when they need live updates after external changes.

Determinism still matters so repeated `rai open` / `rai brief --freeze` calls
produce identical bytes when nothing changed: **the briefing must contain
nothing per-call** (timestamps, usage counts, "N minutes ago", anything that
asks OpenCode). Its clock use is date-granular: the `today` attribute and
history recency, both stable within a day. For the same reason nothing that asks
OpenCode for its sessions (the usage summary) may run inside `status.compute` or
`brief.py`, which run in the MCP server; they belong to `rai status` and
`rai open`.

---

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
- **Ingestion.** Ingestion is now the consumer of `session export`: `rai open`, `rai status`, `rai refresh` and the detached `rai history digest` job read changed sessions through `history.py`, never from inside an MCP tool call. A session is assigned a stable handle, its turns are appended to `.rai/ledger/history/S<n>.jsonl`, and the later background steps embed and digest it.
- **First use.** On the first command after starting OpenCode, `opencode mcp list` may
  say "No MCP servers configured"; about 20 seconds later all servers show as
  connected. That is the background service starting, not a fault.

## Tool-usage log

Every MCP tool call appends a line to `.rai/logs/tools.jsonl`: the tool's name, the
time, the server process id and, for `read_notes`, which view; never arguments or
results. `rai status` summarises it per session.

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

## Card build concurrency

Card and project-note builds use three sequential global stage maps, each capped by `[limits] unit_read_workers` (default 4):

1. `build_cards()` prepares every stale source (deduplicated by source id) and runs all unit reads in one `map_model_calls()` pool. Each finished unit is checked and cached on the main thread; combine/merge/relevance prompts are loaded on the main thread, and worker threads only make model calls or construct pure prompt text.
2. Still in `build_cards()`, all card combines run in a second global map. Each finished card is checked, written, recorded and indexed on the main thread; project notes are not built here.
3. `build_project_notes()` runs one global relevance map for all notes whose card, open questions or project spec changed. Reused notes and projects with no open questions make no model call, and project-level question/spec digests are computed once per batch. A citations-only change reuses the existing relevance and only refreshes the citation map/hash without a model call.

The stages are barriers, not a DAG: concurrent chat model calls never exceed `unit_read_workers`; local `_index_card()` embedding runs on the main thread while combine workers may be active. Single-source calls (`build_card()`, `build_project_note()`, and MCP `refresh_card`) reuse the same helpers with direct main-thread combine/relevance calls where they previously ran synchronously.

Partial progress is stage-granular: completed unit readings remain cached if another unit fails; cards from the combine stage are written as each combine completes; completed project notes are written as each relevance call completes. If a unit-read stage fails, no cards from that batch are written, but a rerun resumes from cached units. If a combine or relevance stage fails, earlier completed cards/notes remain and the next `rai refresh` completes the missing work. `rai cards` and `rai refresh` both use these batch builders; model-only deferral and corpus-map gating stay in the CLI.

Pipeline commands (`refresh`, `ingest`, `cards`, `map`, `manuscript`, `history digest`, `reembed`) use `progress.py` to print a section heading with the work summary before starting, then an indented completion line per source/card/note/theme/digest with the progress counter at the start, e.g. `[2/4] note: built`. Nothing is printed when jobs are merely queued for the worker pool. If a stage is quiet for 30 seconds, a heartbeat line gives the current activity and elapsed time; callbacks that are plain functions still work and simply receive the section/item strings.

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
still times out no work is lost, since card builds commit each unit reading as it is
checked and a rerun resumes (see Card build concurrency above). Two minutes of `startup` allows for `uv run` resolving the
environment on a cold start. `zotero` and `papers` are unchanged. `rai sync` delivers
this to projects whose file is as rai last wrote it; a hand-edited `opencode.jsonc`
gets `opencode.jsonc.rai-new` beside it. This exact file was not loaded by OpenCode
when it was written: `rai selftest --agents` is the acceptance check, and if OpenCode
rejects the per-server object the same object can move to the global `mcp.timeout`.
