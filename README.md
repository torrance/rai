# rai (Research AI): a non-fiction research and writing harness

rai (Research AI) gives a set of models the tools and structured working memory to help you plan, research, and interrogate a piece of non-fiction, while leaving the writing strictly to you. Each pipeline or conversational stage uses its own configured model: `reading` and `summarising` for the pipelines, `research` for the Peer, `sparring` for the Critic, and `embedding`, mixing local Ollama models and OpenCode Go freely.

You write in your own editor under `drafts/` and converse with two primary agents inside **OpenCode 2**:

| Agent | Role & Model Slot | What it can write |
| --- | --- | --- |
| **Peer** (`peer`, default) | Research interlocutor (`[models].research`): interrogates library texts and external candidates via bounded `deep_read`, plans, checks claims (`/check-claims`), manages `K*` working memory, reviews `/tend` plans, and scouts external works on request | `reports/plans/**`, `reports/research/**`; `reports/reading-list.md` via candidate tools; `project.md` only with confirmation |
| **Critic** (`critic`) | Adversarial interlocutor (`[models].sparring`): interrogates drafts, raises numbered objections (`O*`), verifies counter-evidence via `deep_read` / web & paper search, never suggests wording | `reports/feedback/**` only when explicitly asked to save feedback |

Subagents are disabled globally (`subagent: deny`). Deep reading of long books or long external candidates (`C*`, DOI, URL) runs inside `rai`'s `deep_read` MCP tool on `[models].reading`, keeping primary agent context sharp and automatically checking quotations against source text.

Five architectural principles define the harness:

- **Harness and projects are strictly separate.** `rai/` contains only code, prompts, templates, and tests. Projects live in their own directories outside the harness (created by `rai new`).
- **You talk; it records.** Writer commitments—objection dispositions (`dismissed`, `will_address`, `answered`), thesis/structure decisions (`D*`), writer reading status, and candidate decisions (`C*`)—live in `.rai/ledger/commitments.jsonl` (Plane 1) and are mutated solely via MCP tools in response to what you say.
- **Explicit provenance on every boundary.** `.rai/brief.md` is structured XML (`ContextCompiler`) and every structured MCP tool returns a `ToolResult` envelope carrying `origin`, `epistemic_status`, and `voice`. Pipeline cards and maps are marked `orientation_only`; reading status records *only* what the writer has read.
- **Two-plane working memory with sleep-time tending.** Conversational episodes and revisable synthesis nodes (`K1`, `K2`, …) live in `.rai/ledger/knowledge.jsonl` (Plane 2) + SQLite hybrid search. `/remember` and the keep/edit/skip step of `/wrap` let the conversational agent write notes, with your own ideas kept as yours. `/wrap` (`wrap_session`) and `rai refresh` automatically stage sleep-time consolidation proposals in `.rai/pending_tend.json` (`TendEngine`), applied only on your approval (`/tend` or `rai tend`).
- **Canonical JSON inside `.rai/`.** Structured pipeline state (cards, source notes, chapter notes, maps) is stored as canonical JSON; Markdown reports and views are strictly one-way human-readable renders.

---

## Contents

1. [Layout](#layout)
2. [One-time setup](#one-time-setup) and [Testing your setup](#testing-your-setup)
3. [Configuration](#configuration)
4. [Starting a project](#starting-a-project)
5. [Working with Peer and Critic](#working-with-peer-and-critic)
6. [Working memory and sleep-time tending](#working-memory-and-sleep-time-tending)
7. [Writing your drafts](#writing-your-drafts)
8. [Command reference](#command-reference)
9. [Troubleshooting](#troubleshooting)

---

## Layout

Projects live outside the `rai/` repository (for example inside `~/writing/` beside an untouched `~/writing/rai/` clone):

```text
~/writing/                        # your local writing directory
  config.local.toml               # your shared local overrides (keeps rai/ clean!)
  .env                            # your API keys (copied from rai/.env.example)

  rai/                            # the shared harness: code, prompts, templates, tests
    README.md  DESIGN.md  pyproject.toml  uv.lock  .python-version
    config.toml                   # default Ollama address & 5 model stage slots
    src/rai/
      prompts/                    # Context-First prompt templates (PROMPT_VERSION = "5")
      templates/project/          # copied into each project by `rai new`
    tests/

  my-essay/                       # a writer's project (separate git repo)
    project.md  drafts/  sources-local/  references.bib  rai.toml
    .env  config.local.toml       # optional per-project overrides (gitignored)
    reports/                      # agent-generated human outputs
      plans/  research/  feedback/  reading-list.md
    AGENTS.md  opencode.jsonc  .opencode/  .githooks/
    .rai/
      library.db                    # SQLite index: blocks, chunks, vectors, annotations, knowledge_nodes
      brief.md                      # compiled XML <session_briefing> (~3,000 tokens)
      claims.md                     # rendered view of the claims in the ledger
      pending_tend.json             # staged sleep-time tending proposals (until approved/dismissed)
      cards/  sources/              # canonical JSON + rendered .md orientation cards & relevance notes
      corpus/  manuscript/          # canonical JSON maps + chapter notes & rendered .md views
      candidates/                   # cached external metadata & open-access full texts
      ledger/                       # git-tracked append-only JSONL memory:
        commitments.jsonl           #   writer records: objections (O*), decisions (D*), reading, candidates (C*)
        knowledge.jsonl             #   working notes: episodes & semantic nodes (K*)
```

Your generated project `.gitignore` ignores `.rai/*` except `.rai/ledger/`. Everything else in `.rai/` can be rebuilt with `rai refresh`; `.rai/ledger/` is your durable history.

---

## One-time setup

rai splits GPU-heavy work (embeddings and optional local LLMs on Ollama) from local CPU work on your writing machine (OpenCode 2, SQLite + sqlite-vec, PyMuPDF / CPU-only Docling, Pandoc, Zotero local API, `zotero-mcp`, `paper-search-mcp`).

### 1. System tools

```bash
sudo apt install git pandoc
curl -LsSf https://astral.sh/uv/install.sh | sh
```

### 2. Ollama (on your GPU box or locally)

```bash
ollama pull qwen3-embedding:8b-q4_K_M
```

For systemd service settings (`OLLAMA_CONTEXT_LENGTH=262144`, `OLLAMA_FLASH_ATTENTION=1`, `OLLAMA_KV_CACHE_TYPE=q8_0`) or port forwarding (`ssh -N -L 11435:127.0.0.1:11434 you@ollama-server`), ensure `OLLAMA_CONTEXT_LENGTH` matches `[models] num_ctx` so Ollama never evicts and reloads models between OpenCode and `rai`.

### 3. Harness installation

```bash
cd ~/writing/rai
uv sync
cp .env.example ../.env           # place .env in your writing folder (or a project folder)
alias rai='uv run --project ~/writing/rai rai'
```

Populate `.env` (in your writing directory, an individual project folder, or `rai/` as a fallback) with the keys you use:

| Variable | Purpose |
| --- | --- |
| `OPENCODE_API_KEY` / `OPENCODE_GO_API_KEY` | OpenCode Go hosted stage models |
| `TINYFISH_API_KEY` | OpenCode built-in web search |
| `OPENALEX_API_KEY` | Candidate lookup and OpenAlex citation-graph API |
| `UNPAYWALL_EMAIL` | Legal open-access full-text lookup |

### 4. Zotero 8+ and Better BibTeX

1. Enable **Settings > Advanced > Allow other applications on this computer to communicate with Zotero**.
2. Install **Better BibTeX** so every item gets a stable citation key in Zotero's *Citation Key* field and `references.bib` auto-exports with *Keep updated*.
3. Remember: Zotero access is **read-only**. Candidates are added to Zotero by you.

### 5. OpenCode 2

Install OpenCode **v2** (e.g. `npm install -g @opencode/cli` or `https://opencode.ai/v2/install`), confirm `opencode --version` prints `2.x`. OpenCode 1 rejects V2 agent permissions.

---

## Testing your setup

```bash
rai config
rai doctor
rai selftest                     # live verification against Ollama/OpenCode/APIs
rai --project ../my-essay selftest --slow --agents
```

---

## Configuration

Settings and environment files resolve in clear precedence order so `rai/` can remain an unmodified git clone. Local `.env` and `config.local.toml` files are looked for in the project and its parent (the writing directory) only, so a stray file further up, such as `~/.env`, is never picked up. Outside a project, the search stops before your home folder.

- **TOML configuration:**
  `built-in defaults < rai/config.toml < rai/config.local.toml < <writing-dir>/config.local.toml < <project>/rai.toml < <project>/config.local.toml < RAI_OLLAMA_HOST`
- **`.env` secrets:**
  highest priority first: `shell environment > <project>/.env > <writing-dir>/.env > rai/.env`

| Setting | Default | Role |
| --- | --- | --- |
| `[ollama] host` | `http://127.0.0.1:11434` | Ollama endpoint for embeddings and local chat calls |
| `[models] reading` | `opencode-go/deepseek-v4.1-flash` | Card units and internal `deep_read` tool calls |
| `[models] summarising` | `opencode-go/claude-haiku-5-5` | Card combine, project relevance, corpus/manuscript maps, and sleep-time `TendEngine` |
| `[models] research` | `opencode-go/gemini-4-argon` | `peer` OpenCode primary agent |
| `[models] sparring` | `opencode-go/gemini-4-argon` | `critic` OpenCode primary agent |
| `[models] embedding` | `ollama/qwen3-embedding:8b-q4_K_M` (`4096` dims) | Chunk, card, and knowledge-node vectors |
| `[models] num_ctx` | `262144` | Context window sent on Ollama chat calls |
| `[scout] paper_sources` | `["openalex", "crossref", "doaj", "core", "ssrn"]` | Allowed scholarly databases in `paper-search-mcp` |

Run `rai sync` whenever you change `research`, `sparring`, `[ollama]`, `[opencode]`, or `[scout]` settings so `opencode.jsonc`, agent frontmatter, and `.githooks/post-commit` stay in sync without overwriting hand-edited agent prose.

### Per-project settings (`rai.toml`)

Every project has its own `rai.toml` (generated by `rai new` with inline comments):

- `[project]`
  - `name`: short slug / identifier (defaults to folder name if empty); shown in CLI status/sync messages and `<session_briefing project="...">`.
  - `title`: human-readable title (falls back to `name` if empty); used for `<session_briefing title="...">` and the initial `# Title` heading in `project.md`.
- `[zotero]`
  - `collection`: exact Zotero collection name (case-sensitive).
  - `tags` & `tag_match`: tag list and `"any"` (OR) vs `"all"` (AND). If both `collection` and `tags` are set, an item must match both; if both are empty, Zotero ingest is skipped.
  - `data_dir` & `api`: Zotero local `storage/` path (default `~/Zotero`) and read-only local API URL.
- `[limits]`
  - `candidate_max_tokens`: maximum tokens for returning a full candidate via `read_candidate` before falling back to a structural profile (`table_of_contents` + sections).
- `[drafts]`
  - `dir`: draft directory relative to the project root (default `"drafts"`).

---

## Starting a project

Create the project directory outside `rai/` (e.g., inside `~/writing/`, alongside your shared `config.local.toml` and `.env`):

```bash
cd ~/writing
rai new platform-labour-review --title "Platform labour: a review" --tag lit-review
cd platform-labour-review
```

1. Review `rai.toml` and adjust Zotero scope (`collection`, `tags`, `tag_match`) or per-project overrides if needed.
2. Export `references.bib` from Zotero (*Keep updated*).
3. Fill in `project.md` (thesis, intended reader, outline, and **Open questions**).
4. Index and build derived maps:
   ```bash
   rai ingest --dry-run
   rai refresh
   ```
5. Start OpenCode:
   ```bash
   rai open
   ```

---

## Working with Peer and Critic

OpenCode opens directly into **`peer`** (`opencode.jsonc` sets `"default_agent": "peer"`). Switch to **`critic`** via `/agents` or `Shift+Tab` (prefer starting a fresh session with `/new` when switching primary agents so prompt caching stays fast).

### Everyday research loop with Peer

1. **Orient:** Ask what the library covers or gaps around your open questions. Peer reads `<session_briefing>` and searches `search_passages(kind="card")` or `kind="text"`.
2. **Read deeply without flooding context:** For specific snippets, Peer calls `read_location`. For broad questions over an entire book chapter or a **long external candidate** (`C1`, DOI, URL), Peer calls `deep_read`—which reads the few chapters the question and the cached card readings point to (`[limits] deep_read_max_units`, default 3; `deep_read_max_tokens`), reports which it read and which it skipped, and automatically verifies quoted passages. A book with no card yet falls back to the best search hits, with a warning.
3. **Scout on explicit request:** Peer stays strictly inside the library, drafts, and working memory unless you ask it to look outside (`websearch`, `papers_search_papers`, `trace_citations` for OpenAlex forward/backward citation snowballing, `read_candidate`, `save_candidate`).
4. **Verify claims (`/check-claims drafts/ch1.md`):** Walks `unchecked` claims in the draft, inspects library evidence via `search_passages` + `read_location`/`deep_read`, checks exact quotes with `verify_quote`, and updates status via `update_claim`.

### Adversarial interrogation with Critic

1. Ask Critic to stress-test a draft chapter (`drafts/02-argument.md`).
2. Critic reads the full draft, its chapter note, `objections`, `decisions`, and active `K*` working notes (read-only), then presses at most five high-consequence objections via `raise_objections` (`O1`, `O2`, …).
3. When you reply in chat (`"dismiss O1"`, `"will_address O2"`, `"answered O3"`), Critic logs the writer-authoritative status in `commitments.jsonl`. Critic never edits `drafts/`, never rewrites prose, and never mutates `K*` nodes.

### Epistemic provenance rules

Every `<session_briefing>` block and MCP `ToolResult` declares:

- `writer_prose` / `writer_record` (`authoritative`, `voice=writer`): `project.md`, `drafts/`, decisions `D*`, writer reading log, candidate decisions.
- `primary_source_excerpt` (`verified_quote` / `unverified`, `voice=source_author`): primary text from `read_location` and `verify_quote`. A `deep_read` result as a whole is a `pipeline_summary` (its summary and claims are a reading model's synthesis); each of its passages is tagged individually, and only those marked verified are the source's own words.
- `pipeline_summary` (`orientation_only`, `voice=pipeline_model`): cards, project notes, corpus map, chapter notes, manuscript map. Signposts only—never cited as primary proof or treated as writer reading history.
- `agent_memory` (`synthesis`, `voice=research_agent`): `K*` working-memory nodes, session episodes, pending tend operations, and un-disposed Critic objections.
- `external_candidate` (`unverified`, `voice=external`): candidate records (`C*`), open-access web/paper reads, and external `deep_read` findings until ingested into the library.

---

## Working memory and sleep-time tending

- **Episodes & semantic nodes share Plane 2 (`K*` IDs):** Semantic nodes have kinds `concept_note`, `tension`, `source_bridge`, and `thread`, with lifecycles `active`, `superseded` (replaced during consolidation), or `archived` (immutable history). Citation links store immutable `source_key` identities so Zotero cite-key renames resolve dynamically.
- **Session wrap (`/wrap`):** Records any unlogged writer commitments, calls `wrap_session` to write an `episode` `K*` node, and triggers `TendEngine.plan_after_wrap()` when warranted.
- **Sleep-time tending (`/tend` & `rai tend`):** Analyzes overlapping active `K*` nodes or newly refreshed source cards and stages candidate operations (`create_node`, `revise_node`, `consolidate_nodes`, and `ask_writer`, a question for the writer that changes nothing) into `.rai/pending_tend.json`. The background planner never records decisions. Nothing is modified without explicit writer approval:

```bash
rai tend                        # print staged operations (T1, T2, ...)
rai tend --approve T1 --skip T2 # selectively approve/skip from CLI
rai tend --approve-all          # show the plan, confirm, then apply all (add --yes to skip the prompt)
rai tend --dismiss              # discard staged plan
```

Or review interactively in chat with Peer using `/tend` (`tend_memory`).

### Citations inside your library
`rai refs <cite_key>` lists what a source cites and which sources in your library cite it, with the citing page or footnote. It is read from the footnotes and bibliographies rai has already extracted, so it works for books and chapters that OpenAlex covers poorly; `trace_citations` includes the same lists (`local_backward`, `local_forward`) for a library source, even when OpenAlex has nothing. Matches are heuristic (a DOI, or a close title in a compatible year) and are rebuilt at every ingest.

### Source roles
Each source has a role that decides how its card is written: `primary` (letters, archives, interviews, speeches, novels and the like, read for what they contain rather than as an argument), `secondary` (scholarship, the default), `theory` (read for its concepts) or `writer_notes` (your own writing). rai guesses from the Zotero item type (letters, manuscripts, interviews, documents, artworks, films, broadcasts, statutes, cases, hearings and newspaper articles are treated as primary), but you decide: tag an item `role:primary`, `role:secondary`, `role:theory` or `role:writer_notes` in Zotero, or set `role:` in a `sources-local/` sidecar. A newspaper article may be either, so tag it. Changing a source's role rebuilds its card; marking one `writer_notes` removes the card it already had at the next `rai refresh`, since your own writing is not summarised as literature.

### Your Zotero reading trail
With `[zotero] annotations = true` (the default), `rai ingest` and `rai refresh` also read your highlights, margin comments and notes from Zotero and keep them as yours (`read_annotations`, `read_notes("annotations")`). The agents cite them as "your note on p. 47 says ...". They count as evidence that you have looked at a source, but your reading status stays yours to declare.

---

## Writing your drafts

- Put chapters or sections under `drafts/` (`.md` or `.typ`) using Better BibTeX cite keys (`[@key, p. 4]` or `@key[p. 4]`).
- `.githooks/post-commit` automatically runs `rai --project . manuscript && rai --project . brief` in the background whenever a commit touches `drafts/`.
- Inspect state anytime via CLI without editing files:

```bash
rai status
rai show decisions
rai show objections --status unresolved
rai show reading
rai show notes --status all
rai show note K7 --history
rai show pending_tend
```

---

## Command reference

| Command | Purpose |
| --- | --- |
| `rai new NAME [--path P]` | Create a new external project directory from templates |
| `rai doctor` | Verify models, keys, Zotero API, Pandoc, OpenCode 2, and sync state |
| `rai config` | Show active settings and overriding config layer |
| `rai sync [--check] [--force]` | Regenerate `opencode.jsonc`, `AGENTS.md`, `.opencode/`, and `.githooks/post-commit` |
| `rai ingest [--local] [--reembed] [--dry-run]` | Extract and index Zotero scope or `sources-local/` into SQLite + FTS5 + vectors |
| `rai cards [KEY ...] [--all] [--notes-only] [--diff KEY]` | Build or inspect source cards and project notes |
| `rai map [--rebuild]` | Build corpus-wide theme clusters, synthesis, and coverage map |
| `rai manuscript [FILE] [--force]` | Map drafts, extract claims, and rebuild manuscript map |
| `rai brief` | Compile `.rai/brief.md` XML `<session_briefing>` |
| `rai refresh [--no-ingest]` | Run the full pipeline in order and stage post-refresh memory tending |
| `rai tend [--approve-all \| --approve ID \| --skip ID \| --dismiss]` | Inspect or resolve `.rai/pending_tend.json` |
| `rai status` | Check flagged PDFs, stale notes, claim counts, objections, and knowledge health |
| `rai check [FILES ...] [--all]` | Verify verbatim quotations across cards, reports, and active knowledge nodes |
| `rai show WHAT [TARGET] [--history] [--include-deleted]` | Print briefs, maps, ledgers, `notes`, single `note`, or `pending_tend` |
| `rai inspect KEY [--limit N]` | Inspect extracted blocks and location labels for a source |
| `rai open` | Launch OpenCode 2 inside the project with `.env` loaded |
| `rai selftest [--slow] [--agents] [--only EXPR]` | Run live integration checks |
| `rai serve` | Start the `rai` MCP stdio server |

---

## Troubleshooting

- **`Needs OCR` / `low_text`:** Run `ocrmypdf in.pdf out.pdf`, re-attach in Zotero, and run `rai ingest`.
- **A tool call times out (`refresh_card`, `deep_read`):** OpenCode cuts a tool call off after the `timeout.execution` set for the `rai` server in `opencode.jsonc` (15 minutes by default here). For `refresh_card` on a very long book, run `rai cards <KEY>` in a terminal instead: unit readings already done are kept, so a rerun resumes. For `deep_read`, lower `[limits] deep_read_max_units` in `rai.toml`, or raise `timeout.execution` (milliseconds) for the `rai` server. If you edited `opencode.jsonc` by hand, `rai sync` writes `opencode.jsonc.rai-new` beside it with the current settings; merge the `timeout` line from it.
- **First command after starting OpenCode says "No MCP servers configured":** OpenCode starts a background service on first use, and the servers connect about 20 seconds later. Wait and try again; nothing is wrong.
- **Stale notes or embedding mismatch:** Run `rai refresh` for stale cards/maps or `rai ingest --reembed` after changing `[models].embedding`.
- **OpenCode rejects config (`V2 permissions...`):** You have OpenCode v1 on PATH; uninstall it and install OpenCode v2.
- **Unrecorded commitments:** Ask the agent to confirm or run `/wrap`; verify via `rai show decisions` / `rai show objections`.
- **Staged tending proposals piling up:** Run `/tend` with Peer or `rai tend` in your terminal to approve, selectively skip, or dismiss `.rai/pending_tend.json`.
