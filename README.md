# rai: a research assistant for non-fiction writers

rai helps you plan, research and test the argument of a piece of non-fiction (a book, a thesis, a long essay) while leaving the writing to you. You keep your sources in Zotero and write in your own editor. rai reads your sources, keeps track of what you have said and decided, and gives you two AI conversation partners to work with:

- **Peer**, a research partner: it finds and reads passages in your library, plans with you, and (only when you ask) looks for works outside your library.
- **Critic**, a sceptical reader: it reads a draft and presses the few objections a hard-nosed specialist would raise.

Neither of them writes your prose. They cannot edit your drafts, they will not suggest wording, and anything they say about your sources can be checked against the source's own text.

You talk to them in **OpenCode**, a chat application that runs in your terminal. rai is the part that sits behind it: it prepares your library so the agents can search it, keeps your conversations and records, and gives the agents a way to look things up.

---

## Contents

1. [How rai works](#how-rai-works)
2. [Setting up](#setting-up) and [checking your setup](#checking-your-setup)
3. [Configuration](#configuration)
4. [Starting a project](#starting-a-project)
5. [A working session](#a-working-session)
6. [Working with Peer](#working-with-peer)
7. [Working with Critic](#working-with-critic)
8. [What rai remembers](#what-rai-remembers)
9. [Your sources](#your-sources)
10. [Your drafts](#your-drafts)
11. [Command reference](#command-reference)
12. [Troubleshooting](#troubleshooting)

---

## How rai works

A little of what is going on inside rai makes it much easier to use well. There are five ideas.

### 1. rai prepares your library before you ask anything

When you run `rai refresh`, rai reads every source in your Zotero project scope and every file in `sources-local/` (or run `rai ingest` for Zotero alone, or `rai ingest --local` for local files). It splits each one into short passages, keeps their page or section locations, and indexes them so they can be found two ways: by exact words and by meaning (so a search for "workers being switched off by an algorithm" can find a passage about "deactivation"). That index is what lets the agents search your whole library in a second.

On top of that index, rai prepares some orientation material — a separate reading model builds the first three rows, and rai itself indexes your drafts without a model:

| What | What it is |
| --- | --- |
| **Source card** | A short summary of one source: what it argues, its structure, its key terms and claims, each pointing to a page. It exists so an agent can decide *which* sources and *which parts* are worth opening. |
| **Relevance note** | A few lines on how that source bears on each of your **open questions** (the list you keep in `project.md`). |
| **Corpus map** | A model's reading of the whole library: its main themes, where sources disagree, and which of your open questions are well covered or barely touched. It is the model's map, not your own. |
| **Draft index** | A deterministic section index of your drafts (headings, line and paragraph ranges, word counts, citations, `TODO` markers, and opening sentences from the raw draft). Built without a model so agents can do targeted reads. |

The first three are written by AI models, so treat them as **signposts, never as proof**. The draft index is different: its headings and ranges are worked out mechanically, and its previews are your own opening words. The rule rai follows throughout is: *maps point, sources prove.* A map is a model's reading, never your own map or knowledge. Anything an agent tells you about what a source says should come from the source's own words, and quotations are checked against the real text before they are shown to you.

### 2. Everything an agent starts with is one briefing

Agents do not remember earlier conversations on their own. At the start of a session rai gives each of them a **briefing**: a short document (a few pages, kept to a fixed size) holding your thesis and open questions, a section index of your drafts, what is in the library, what you have read, unresolved objections, your decisions (each with its date), and short summaries of the most recent sessions.

The briefing is rebuilt whenever something is recorded, so when you tell Peer a decision and it says "recorded", the next turn already shows it. For anything older or more detailed, the agents search the conversation history.

### 3. Everything you say is kept; only your records are authoritative

rai keeps every conversation turn in the project word for word; tool calls are recorded with bounded arguments and results. When you refer to the past, an agent searches it, reads around the hits, and tells you who said what and when: "On 3 October you said ...", or "I suggested ... and you weren't convinced."

Alongside the conversations are your **records**: your decisions, your reading log, your responses to objections, and your candidate decisions. These are written only when you say them, in your words. A recorded decision stands until you withdraw it. If something you said later seems to contradict one, the agent tells you both, with dates, and asks rather than choosing for you.

### 4. Your words, sources' words, and a model's words are kept apart

rai labels everything by who said it, and the agents are told to respect the labels:

- **Your words**: `project.md`, your drafts, your own notes in `sources-local/` (`role: writer_notes`), your recorded decisions and reading log, and your Zotero comments and notes. The agents treat these as authoritative. A Zotero highlight is the source's wording you marked, not your own prose.
- **A source's words**: passages read straight from a source, and quotations that rai has checked against the source's text.
- **A model's reading**: source cards, the corpus map, summaries from deep reads, session digests, and what an AI agent said in an earlier conversation (including Peer or Critic). Useful for finding things, never evidence. A map is the model's reading of your library, not your own map, categories or knowledge.

An agent is instructed not to mark something as yours unless you said it. `rai audit` lists every record labelled as yours and shows who really wrote it, and reports any that lack your words.

### 5. The agents work through a fixed set of actions

Inside OpenCode the agents can only do what rai allows. Both can search and read your library, look things up in earlier conversations, and record what you tell them. Neither can edit your drafts or anything inside `.rai/`. Peer can write plans and research reports into `reports/` only when you ask or approve; Critic can save feedback to `reports/feedback/` when you ask or agree. Peer searches the web and scholarly databases only when you ask; Critic may also look outside to sharpen an objection.

### Quick guide: when do I run what?

| Situation | What to do |
| --- | --- |
| Start working | `rai open` |
| You decided something, answered an objection, or read a source | Just say so in chat; the agent records it |
| You added or changed sources in Zotero | `rai refresh` |
| You changed the thesis, reader, open questions or scope notes in `project.md` | `rai refresh` |
| You changed `[models] reading` or `summarising` in `rai.toml` | `rai refresh` rebuilds new/changed material and reports what was deferred; `rai refresh --all-stale` rebuilds it when ready (digests at most 20 per run) |
| You edited a draft | Commit it (rai updates in the background), or `rai manuscript` |
| You want to find something from an earlier session | Ask the agents, or run `rai history search` |
| You said something you don't want kept | `rai history sync` first if the session is current, then `rai history forget S14` |
| You want something in front of the agents every session | Put it in `project.md`, or in your own notes file in `sources-local/` |
| You want to know what is out of date | `rai status` |
| You want to check what a refresh will cost before running it | `rai refresh --dry-run` (from the current index) |

---

## Setting up

You do this once per machine. rai splits heavy work (computing search embeddings) from the rest. Its reading and summarising calls can use OpenCode Go (the default), OpenCode Console, Command Code, or Ollama; set them in `rai.toml`. Search embeddings use Ollama. The Peer and Critic chat agents use whatever model OpenCode has access to. The machine you write on needs OpenCode, Zotero, Pandoc and a few small tools; the embedding model can run on the same machine or on a more powerful one you can reach over the network.

### 1. System tools

```bash
sudo apt install git pandoc
curl -LsSf https://astral.sh/uv/install.sh | sh
```

### 2. Ollama (for search embeddings)

Ollama is a program that runs AI models on a computer you control. rai uses it by default for search embeddings: it turns passages into the numeric "meaning fingerprints" that make search-by-meaning work. Install it on this machine or on a more powerful one, then:

```bash
ollama pull qwen3-embedding:8b-q4_K_M
```

If Ollama runs on another machine, point rai at it with `[ollama] host` (for example through an SSH port forward: `ssh -N -L 11435:127.0.0.1:11434 you@ollama-server`). You can also use an Ollama chat model for rai's own reading and summarising stages by naming it in `rai.toml`; the Peer and Critic agents use whatever model OpenCode has.

If you use an Ollama model for reading or summarising, give it a large context window. rai sends a short source as one whole unit (up to about 60,000 tokens by default; longer sources are split into units of up to 40,000), and Ollama's default context is 4,096, so long reads would be silently cut short. Set the context as high as the model allows — at least 65,536 — either server-wide with `OLLAMA_CONTEXT_LENGTH=65536` when starting `ollama serve`, or in a model's Modelfile (`PARAMETER num_ctx 65536`, then `ollama create` and use that model's name in `rai.toml`). If your model's maximum is smaller, lower `single_unit_tokens` and `unit_max_tokens` in `[limits]` to fit.

### 3. rai itself

Clone the rai repository wherever you keep programs, then install its dependencies:

```bash
cd /path/to/rai
uv sync                                      # default PyTorch (CPU; MPS on Apple Silicon)
alias rai='uv run --project /path/to/rai rai'   # add to your shell profile
```

The default install works everywhere and installs no CUDA or ROCm libraries. To use a local GPU, choose exactly one backend instead of the plain `uv sync`:

```bash
uv sync --no-group cpu --group cuda          # NVIDIA GPU
uv sync --no-group cpu --group rocm-gfx10    # Radeon RX 5000/6000, Pro W5000/W6000
uv sync --no-group cpu --group rocm-gfx11    # Radeon RX 7000, Pro W7000, Ryzen AI 300/400
uv sync --no-group cpu --group rocm-gfx12    # Radeon RX 9000, Pro W9000
uv sync --no-group cpu --group rocm-gfx9     # Instinct MI
```

The CUDA and ROCm groups install the matching PyTorch build so Docling can use the GPU. Keep one of `cpu`, `cuda` or a `rocm-gfx*` group enabled: dropping all of them falls back to PyPI's default torch wheel, which on Linux and Windows is a CUDA build. If you choose a GPU group, use the same flags with `uv run`, or add `--no-sync` after installing, so uv does not restore the CPU build. For example, on a Radeon RX 6000 card:

```bash
alias rai='uv run --project /path/to/rai --no-group cpu --group rocm-gfx10 rai'
```

AMD publishes ROCm's GPU-specific device code in separate packages, so the ROCm groups are split by GPU family. Each group installs only its family's device code, not every AMD GPU's. Pick the group that matches your hardware:

| Group | Hardware |
| --- | --- |
| `rocm-gfx10` | Radeon RX 5000/6000, Radeon Pro W5000/W6000 |
| `rocm-gfx11` | Radeon RX 7000, Radeon Pro W7000, Ryzen AI 300/400 integrated graphics |
| `rocm-gfx12` | Radeon RX 9000, Radeon Pro W9000 |
| `rocm-gfx9` | AMD Instinct MI |

If you are unsure, check your GPU model or run `rocminfo | grep -m1 gfx` and match the prefix: `gfx10xx` uses `rocm-gfx10`, `gfx11xx` uses `rocm-gfx11`, `gfx12xx` uses `rocm-gfx12`, and `gfx9xx` uses `rocm-gfx9`. The ROCm packages are pinned to ROCm 7.14; if you move to a newer ROCm wheel, update the index URL, the `7.14.*` pins and the `triton-rocm==3.9.*` pin together.

Docling picks the GPU automatically when the installed PyTorch has one. To force CPU while a GPU build is installed, for example while Ollama is using the GPU, set `DOCLING_DEVICE=cpu` in the project's `.env`. Other values are `auto` (the default), `cuda`, `cuda:N`, `mps` and `xpu`; ROCm is exposed through PyTorch's CUDA API, so `cuda` is the value for ROCm too.

On older Radeon hardware, PyTorch's ROCm build may throw Triton "unsupported target" errors during PDF extraction, leaving tables incomplete. If that happens, set `TORCH_DISABLE_NATIVE_JIT=1` in the project's `.env` or your Rai env file; it sends those operations through PyTorch's standard kernels instead.

rai can be installed anywhere; it is not tied to where your writing project lives.

Create the user-level env file for your API keys (or put a `.env` in an individual project):

```bash
config_home="${XDG_CONFIG_HOME:-$HOME/.config}"
case "$config_home" in /*) ;; *) config_home="$HOME/.config" ;; esac
mkdir -p "$config_home/rai"
chmod 700 "$config_home/rai"
cp .env.example "$config_home/rai/env"
chmod 600 "$config_home/rai/env"
```

`XDG_CONFIG_HOME` must be absolute; if it is unset or relative, rai uses `~/.config`. Fill in that `env` file with the keys you use. Lines may be written as `KEY=value` or `export KEY=value`, as in a shell profile.

| Variable | What it is for |
| --- | --- |
| `OPENCODE_API_KEY` (or `OPENCODE_GO_API_KEY`) | rai's OpenCode Go and OpenCode Console calls. OpenCode authenticates the chat agents itself; for `opencode` or `opencode-go` agents it can also use this key from the environment, while third-party agent providers need their own OpenCode connection |
| `COMMANDCODE_API_KEY` (or `CMD_API_KEY`) | Rai's Command Code subscription calls, when a `[models]` stage names `commandcode/…`. Needs API access: a GOAT/Pro/Max/Team or Provider plan, or pay-as-you-go credits (the $1 Go plan alone has none) |
| `TINYFISH_API_KEY` | Web search, when you ask an agent to look outside the library |
| `OPENALEX_API_KEY` | Looking up works and following citations in the OpenAlex scholarly database |
| `UNPAYWALL_EMAIL` | Finding legal open-access full texts of candidate works |

### 4. Zotero and Better BibTeX

1. In Zotero 8 or later, turn on **Settings > Advanced > Allow other applications on this computer to communicate with Zotero**.
2. Install **Better BibTeX**, a Zotero plugin that gives every item a stable *citation key* (such as `ruiz2021platform`). Those keys are how you cite in your drafts and how rai refers to sources. Exporting `references.bib` is optional for rai itself, but your own Pandoc/Typst builds may use it, and `rai selftest` checks that it covers the project's Zotero scope.
3. rai only ever *reads* Zotero. It never adds or changes items: when it suggests a new work, you add it to Zotero yourself.

### 5. OpenCode 2

Install OpenCode **version 2** (`npm install -g @opencode/cli`, or the installer at `https://opencode.ai/v2/install`) and check that `opencode --version` prints `2.x`. Version 1 will not work with rai's project files.

## Checking your setup

```bash
rai doctor                         # checks configured model providers and keys, Ollama, Pandoc, OpenCode and, in a project, Zotero, agent models and project-file drift
rai config                         # shows every setting in force and whether rai.toml overrides it
rai selftest                       # tries your real services end to end
rai --project /path/to/my-essay selftest --slow --agents    # also runs a real pipeline and real agent sessions
```

`rai doctor` is the one to run first, and again whenever something stops working: it says what to fix.

---

## Configuration

rai has built-in defaults. Each project has one `rai.toml`; a setting left out of it uses the built-in default, so you only write what differs. Run `rai config` to see every setting in force, including the built-in defaults and the values `rai.toml` overrides.

Secrets never go in `rai.toml`. They live in two files: a project's `.env` and the user-level `env` file. They are found with this priority: your shell's environment, then the project's `.env`, then `${XDG_CONFIG_HOME:-$HOME/.config}/rai/env`. rai does not read `.env` files from a project's parent folder or from the rai installation. Two non-secret environment overrides exist: `RAI_OLLAMA_HOST` changes the Ollama host, and `RAI_LOG_NAME` changes the log file name (the post-commit hook uses it for `hook.log`).

### The models

rai asks two different sets of models for help, configured separately.

**Models rai calls itself** live in `[models]`. A value is `provider/model`, or a bare Ollama model name:

- `opencode-go/...` — your OpenCode Go subscription.
- `opencode/...` — OpenCode Console, the pay-as-you-go gateway.
- `commandcode/...` — Command Code (needs API access: a GOAT, Pro, Max, Team or Provider plan, or pay-as-you-go credits; their $1 Go plan alone has none). Model IDs may themselves contain a slash, as in `commandcode/deepseek/deepseek-v4.1-flash`. Only models that serve `/chat/completions` work here — Claude models, which Command Code serves only through a different endpoint shape, are not supported for rai's own calls. Rai always asks Command Code to run such calls only on zero-retention upstreams, so a model with none available fails instead of falling back; retry later or choose another model. `rai doctor` accepts only models that serve `/chat/completions`, but it cannot tell whether your plan includes a particular model — the first real call is the proof.
- `ollama/...` — a model on your Ollama server. A bare name such as `qwen3.6:27b` is shorthand for `ollama/qwen3.6:27b`.

Both OpenCode providers use the same `OPENCODE_API_KEY`; the provider name decides which plan is billed. Command Code uses `COMMANDCODE_API_KEY` (or `CMD_API_KEY`). Ollama needs no key. OpenCode Console's free-tier models work only inside OpenCode, so use a paid Console model, OpenCode Go, Command Code or Ollama for rai's own calls.

| Setting | Default | What it does |
| --- | --- | --- |
| `[models] reading` | `opencode-go/deepseek-v4.1-flash` | Reads your sources when building source cards, and does the bounded "deep reads" Peer or Critic asks for |
| `[models] summarising` | `opencode-go/deepseek-v4.1-flash` | Writes the combined card, relevance notes, the corpus map, and the session digests |
| `[models] embedding` | `ollama/qwen3-embedding:8b-q4_K_M` | Turns passages into searchable meaning fingerprints (`embedding_dims = 4096`) |
| `[ollama] host` | `http://127.0.0.1:11434` | Where rai reaches Ollama |

Embeddings currently use Ollama only. If you change the embedding model or `embedding_dims`, run `rai reembed`: it recomputes every vector (the library, its cards and the conversation history) from text rai already holds, without re-reading any source.

**Models for the chat agents** live in `[agents]`. Write any model OpenCode can reach: `opencode-go/...`, `opencode/...`, `ollama/...`, or a third-party provider such as `anthropic/...`. Add `#variant` if the model publishes one. The provider must be connected in OpenCode first. For an agent, `ollama/...` means OpenCode's own Ollama provider, not rai's `[ollama] host`; configure that provider in OpenCode.

| Setting | Default | What it does |
| --- | --- | --- |
| `[agents] peer` | `opencode-go/deepseek-v4.1-flash` | The model behind **Peer** |
| `[agents] critic` | `opencode-go/gemini-4-argon` | The model behind **Critic** |

If you change `[agents]`, the `[opencode]` or `[scout]` sections, run `rai sync` so the project's OpenCode files follow (see [below](#what-rai-sync-does)). `rai doctor` checks both agent models against `opencode models`. If you change `[models] reading` or `summarising`, the cards, notes, maps and digests already built ("summaries" below) are out of date only because the model changed. `rai refresh` then rebuilds new and changed material under the new model and *defers* those older summaries, reporting how many there are; run `rai refresh --all-stale` when you are ready to rebuild them too (history digests at most 20 per run). Moving the same model to a different provider (for example `opencode-go/x` to `opencode/x`) counts as a change. Use `rai refresh --dry-run` first to see what would be rebuilt now and what would be deferred.

Other settings you may meet: `[scout] paper_sources` (which scholarly databases the paper search may use; the default leaves out science and computing sources that crowd out social science and humanities results), and `[limits]` (for example `deep_read_max_units`, how many chapters of a book one deep read may open, default 3; `candidate_max_tokens`, the most an open candidate read may return internally, default and maximum 9000, so longer works come back as a profile with sections (reads through the agent tools are capped at 4,000 tokens per call regardless, and a smaller configured value still governs); and `unit_read_workers`, how many chat model calls may run at once during card builds (unit reads, card combining and project-note relevance) and deep reads, default 4).

### Per-project settings (`rai.toml`)

Every project has one `rai.toml`, written by `rai new`. It contains the project's own settings and, as comments, the built-in default for every optional setting:

- `[project]`: `name` (short label shown in messages) and `title`.
- `[zotero]`: which Zotero items belong to this project.
  - `collection`: the exact (case-sensitive) name of a Zotero collection.
  - `tags` and `tag_match`: Zotero tags, matched as `"any"` or `"all"`. If you set both a collection and tags, an item must match both. If you set neither, `rai refresh` skips Zotero (handy if you only use `sources-local/`); plain `rai ingest` needs a scope, `--all`, or `--local`.
  - `data_dir` and `api`: where Zotero keeps its files (default `~/Zotero`) and its local address. You rarely change these.
  - `annotations`: whether rai also reads your highlights and notes from Zotero (default `true`).
- `[drafts]`: `dir`, where your drafts are (default `drafts`). Leave it as it is unless you also change the agents' permissions.
- Optional overrides, commented out in the file: `[models]`, `[agents]`, `[ollama]`, `[opencode]`, `[scout]` and `[limits]`. Uncomment only what this project needs; anything left commented follows rai's built-in default. Settings are per project: another project needs its own copy of an override.

### What `rai sync` does

Several files in each project are generated by rai from your settings: `opencode.jsonc` (OpenCode's configuration), `AGENTS.md` (the agents' house rules), `.opencode/` (the agents) and `.githooks/post-commit`. `rai sync` brings them up to date. If you have edited one by hand, rai keeps your edits; when it has a newer version, it writes that beside the file as `<file>.rai-new` for you to merge (or use `rai sync --force` to overwrite). An agent file's `model:` line is the one exception: rai updates it in place. `rai sync --check` only reports what is out of date.

---

## Starting a project

From the directory where you want the project to live:

```bash
rai new platform-labour-review --title "Platform labour: a review" --tag lit-review
cd platform-labour-review
```

`--tag` (repeatable) and `--collection` say which Zotero items are in scope.

Then:

1. **Check `rai.toml`.** Make sure the Zotero scope picks up the right items.
2. **Optionally export `references.bib`** from Zotero if your own build uses it or you want `rai selftest`'s Zotero key check; rai reads citation keys from Zotero.
3. **Fill in `project.md`.** This is the most important file you write for rai:
   - **Thesis**: one rough paragraph of what you intend to argue or find out.
   - **Reader**: who it is for and what they already know.
   - **Outline**.
   - **Open questions**: the questions the project must answer, one per line. rai relates *every* source to these, and the corpus map reports how well your library covers each. Give each a short name in square brackets, such as `- [q-autonomy] How free are riders to refuse work?`. The name is what maps and decisions link to, and it survives you reordering the list. Keep them current: a question you do not list is a question rai cannot see.
   - **Scope notes**: what is in and out.

   Changes to any section except the outline (such as thesis, reader, open questions, scope notes, or custom sections you add) cause rai to redo the relevance notes. Changes to the outline do not.
4. **Index and summarise your library:**
   ```bash
   rai ingest --dry-run      # lists what would be ingested
   rai refresh --dry-run     # shows what would be rebuilt from the current index, and roughly how many model calls
   rai refresh
   ```
   `rai refresh` does everything in order: reads new or changed sources into the index, imports recent conversations, indexes your drafts, builds source cards and relevance notes for anything out of date, updates the corpus map, writes waiting history digests, and rebuilds the briefing. One exception: summaries that are out of date *only* because you changed the reading or summarising model are deferred (and reported) rather than rebuilt — new and changed material still builds under the new model, and `rai refresh --all-stale` rebuilds the deferred summaries when you are ready (digests at most 20 per run). The first run on a large library takes a while and makes many model calls. While it runs, rai prints each pipeline section before starting and an indented progress line as each source, card, project note, map theme or digest finishes; if nothing is printed for 30 seconds it shows a still-working line with the current activity and elapsed time. It is safe to interrupt and run again: finished unit readings, cards and notes are kept.
5. **Start working:**
   ```bash
   rai open
   ```

---

## A working session

`rai open` brings recent conversations into the project's history, rebuilds the briefing and freezes `.rai/brief-frozen.md` for the session, starts a background job that summarises the sessions that have ended, and then starts OpenCode in your project.

OpenCode starts with **Peer**. Switch to **Critic** with `/agents` or Shift+Tab, and start a fresh session with `/new` when you do (the two partners work from different instructions, and a fresh session keeps each fast and uncluttered). Starting `/new` inside an already-open OpenCode window reuses the session-start snapshot (`.rai/brief-frozen.md`) to keep caching warm; run `rai brief --freeze` in another terminal or restart `rai open` if you want `/new` to load fresh state (or ask the agent to check live updates via `read_notes("brief")`). Freezing also updates the open window's snapshot from its next turn. The first time you start OpenCode in a while, its tools can take around twenty seconds to connect.

In the session you just talk. Some things happen because you say them:

> "Keep the Weber comparison in chapter 2." → recorded as a decision (`D1`)
> "I've read chapters 1 and 2 of Smith." → recorded in your reading log
> "O3 is fine, don't raise it again." → objection `O3` is marked dismissed
> "Add the Smith paper to my shortlist." → candidate `C4` is added
> "Put C5 on the maybe pile; don't show me C6 again." → recorded on the reading list

There is nothing to do at the end of a session: just close OpenCode. `rai` picks the conversation up the next time you run `rai open`.

An agent may offer a reading candidate or a report, but it does not record or write one until you answer, ask or agree. An offer you don't answer records nothing. Every agent confirms what it records in one line ("Recorded: O3 dismissed"). If it does not say so, it did not record it: ask again.

---

## Working with Peer

Peer is your research partner. It starts every session already knowing your thesis, open questions, the shape of your library and drafts, your decisions, and summaries of recent sessions; it can also look things up in earlier conversations.

### What to ask it

- **Orient yourself:** "What does my library say about deactivation?", "Which of my open questions are weakest?", "Which sources are worth reading in full for q-autonomy, and which sections?"
- **Read closely:** "What does Ruiz say about ratings on pp. 80-95?" Peer finds the passages, reads them, and shows exact quotations with page references (each checked against the source's real text).
- **Compare and plan:** "Does my outline cover everything in the corpus map?", "Where is the argument thin?", "What would a reader expect me to cite here?"
- **Talk it through:** Peer will brainstorm freely, but for a hard critique of a draft it points you to Critic.
- **Look outside, when you want to:** "Find scholarship that disagrees with this", "Who cites this book?" Peer does not go looking outside your library, drafts and earlier conversations unless you ask it to; reading a work you point it to, or one a held text cites, is not a search.

### How Peer reads

Understanding this helps you ask better questions.

1. **Searching.** Peer searches your passages by meaning and by exact words. It can also search the source cards, which is how it finds *which* sources are about a topic before opening them.
2. **Reading passages.** For a specific point, it reads the text around the best hits, with page locations.
3. **Deep reads.** For a broad question over a whole book (or a long outside text), reading everything would swamp the conversation. So Peer asks rai for a **deep read**: a separate reading model opens the few chapters most likely to answer the question (it decides from the source cards and a search), reads them in full, and returns a synthesis and the key passages. The result says which sections (and, for a targeted section, which paragraphs) were actually read, whether the reading was cut short, and which chapters were skipped, so you can ask Peer to continue or read another. For extraction tasks it can also return just the checked quotations and locations, paged for the rest. If one chapter cannot be read, the rest of the reading is kept and the failed chapter is reported as skipped. The synthesis and claims are the model's reading; only the passages marked verified are the source's own words.
4. **Verifying.** Before Peer quotes anything, it checks the wording against the source. If it finds the passage is worded slightly differently, it uses the real wording.

Most large rai read results are paged rather than returned whole (about 20 KB per page): a result that was cut short carries an exact follow-up call — its `next` call, or a footer line on text views — to fetch the next page. Every tool result stays in the conversation and is sent again on every later model call, so fetching pages you do not need makes the session slower and more expensive. Peer is told to keep reads narrow, follow a follow-up call only when that part is needed, and say what it did not read when it stops short.

### Going outside the library

Only when you ask, Peer can search the web and scholarly databases and follow citation chains (who a work cites, who cites it). It presents each assessed work in chat with its authors, year, venue, reference, how much of it Peer actually read, and a recommendation: which parts to read, and why. Peer does not record a work until you answer.

The reading list in `reports/reading-list.md` holds the works recommended to you, wherever they are: in your library, not yet acquired, or held only in print. It is not a backlog. A work is listed only when you say so: "add this to my shortlist", "put this on the maybe pile", or "don't show me this again"; an offer you don't answer records nothing, and a work that seems irrelevant now may come up again later. Agents do not need to read that file: they use `read_notes("candidates")` for the list and `read_notes("candidates", candidate="C9")` for one work's full assessment record.

- A recommended work you do not hold is marked **Not in your library**.
- A recommended work you already hold keeps its place on the list and is marked **In your library** with the library's title, authors and year. Add a held work by its cite key.
- Reading is recorded against the recommendation. "I've read chapter 2 of Lafont" keeps the work on the shortlist and shows `read so far: ch. 2`. When you have read the whole work or the part recommended for it, it moves to **Read** with what you read, when, and why it was recommended. Read works stay there.
- A work held only in print can be marked read by its `C` id ("I've read C21").
- Ask "what should I read next?" and Peer uses your shortlist, with works in progress first, whether or not you hold them.
- "Drop C14, I don't need it" moves it to **Not shown again** as one compact line; the full record stays in your ledger and in `rai show candidates --status dismissed`.

Matching uses a shared DOI, URL, OpenAlex identifier or ISBN, or for books with no shared identifier, the title and first two authors; years are ignored, so editions match. If a listed work's title is close to something in your library but rai cannot be certain, it is shown as a possible match, and an agent will ask you whether it is the same work. Your answer decides, and you can overturn any match, automatic or confirmed, in chat. Dismissed works are not offered possible matches. A candidate record is a prior assessment, not a reading of the work: if you ask Peer about the work in a later session, it re-reads it before discussing its content. rai never adds anything to Zotero. To bring a shortlisted or maybe-pile work into your library, add it to Zotero yourself and then run `rai refresh`: from then on it is an ordinary source.

For works in your own library there is also `rai refs KEY`, which uses the footnotes and bibliographies rai has already read to list what a source cites and which other sources in your library cite it (with the page). It works well for books and chapters the online databases cover poorly. The matches are heuristic (by DOI, or by a close title and year), so treat them as leads.

### What Peer writes

Short answers stay in the chat. If you ask for a report, or accept Peer's offer to write one, substantial cited findings go to `reports/research/` and longer plans to `reports/plans/`. Peer says where it saved them. It does not write a report or plan on its own initiative. It may propose edits to `project.md` in the chat, but makes them only after you approve each one.

---

## Working with Critic

Critic's job is to disagree with you usefully.

1. Ask it to stress-test a draft: "Critique `drafts/02-argument.md`."
2. Critic reads the whole draft (or uses the draft index for a single section), and first checks what is already settled: objections you dismissed (it will not raise them again), objections you answered (it looks again only if the paragraph has changed since), and your decisions. It also searches earlier conversations for settled discussion of the draft. It may check a factual claim or look for the strongest opposing view in your library or, if it helps, outside.
3. It raises **at most five** objections, most important first. Each gets an id (`O1`, `O2`, ...) and a paragraph range, for example "O12 (para 14): the survey is from 1958". It says when an objection is its own judgement rather than something the sources show.
4. You respond in chat, and Critic records your response:

   | You say | Recorded as |
   | --- | --- |
   | "O12 is fine, don't raise it again" | **dismissed** |
   | "I'll fix O13 later" | **will address** (Critic reminds you later) |
   | "I've dealt with O14" | **answered** |
   | "Reopen O12" | **open** again |

   The objection stays Critic's; what you made of it is recorded as yours.
5. Critic never edits your drafts and never suggests wording. There is nothing to do at the end of a session: the conversation is kept.

If you want the feedback kept, ask: Critic saves it to `reports/feedback/<draft>.md`. `rai show objections --status unresolved` lists every objection that is still open or that you promised to address.

---

## What rai remembers

### The picture

rai keeps two things beside your sources:

- **Every conversation turn, word for word.** Each session gets a handle (`S1`, `S2`, ...) and each numbered entry in it is a **turn** (`S14 T32`). Every turn carries its date and who produced it: you, an AI agent, or a tool. Tool calls also keep their arguments, status and result so an agent can see what was run; very large values are shortened and marked.
- **Your records.** Decisions (`D1`, ...), your responses to objections (`O1`, ...), your reading log, your shortlist and maybe pile, and works you dismissed (`C1`, ...). These are written only when you say them, in your words.

Afterwards, a model writes a short **digest** of each session: a title, a summary, the topics, the writer's positions and where the session left off, with turn numbers. A digest is an index into the conversation, never a record of what was said. The agents are told to open the turns before relying on one.

### How the agents use it

Agents look things up whenever a new topic comes up or a conversation branches, and when you refer to the past. They tell you who said what and when. They treat the past as context, not as a ruling: anything said earlier (by you or by them) may have been mistaken, or may have changed since, so they check before relying on it, and point out old leads that may be worth revisiting. A newer word from you beats an older one, and a recorded decision stands until you withdraw it. When the two disagree, the agent tells you both and asks.

The current conversation is not in the history yet. It is added the next time `rai open`, `rai status` or `rai refresh` runs, so start your sessions with `rai open`.

### Your records: say it and it is recorded

The agents record only what you actually said, and put your own words alongside the record. They never log their own suggestions as your decisions. Decisions show where you said them ("said in S14 T32"), and `rai audit` shows it for every record.

- **Decisions.** Say a decision plainly ("we're centring chapter 2 on deactivation"). To withdraw one: "withdraw D2". Recent decisions are in every briefing (up to 25, fewer when space is tight); `rai show decisions` lists them all, and the agents check the full list before reopening a settled point.
- **Reading.** Your reading log says which sources you have read, and how much ("chapter 2 only"). Only you set it: agents have no reading status of their own and will not assume you have read something you have not told them. Your highlights and comments in Zotero show you have *looked* at a source, but they do not count as having read it.
- **Objections and candidates.** See Critic and Peer above.

Everything is kept in plain-text logs inside the project, in `.rai/ledger/`. Your records are append-only; the history is append-only except that `rai history forget` blanks the turns you name. Your project's git repository tracks this folder (and nothing else in `.rai/`), so committing your project backs up your records and conversations. Everything else in `.rai/` is derived or a cache that rai can rebuild, so if it is ever damaged you can delete it; the ledger is the one part to protect.

### "Remember that."

You don't need to ask: rai keeps the conversation, and the agents find it again with `search_history` when it comes up.

If it is something you want in front of the agents at the start of every session (a scope rule, a standing preference, a definition), put it in `project.md` (Peer can propose the edit), or in your own notes file in `sources-local/` marked `role: writer_notes`. Those files are part of your library, in your voice, and the agents search them like any other source.

### Nothing to do at the end of a session

Just close OpenCode. `rai` picks the conversation up the next time you run `rai open`. Starting with `rai open` matters: it is what brings the last session into the history.

### Finding things yourself

The agents have `list_sessions`, `search_history` and `read_history`. From a terminal:

```bash
rai history list                              # sessions, newest first
rai history show S14                          # a session's digest and first turns
rai history show S14 --turns 30-40            # read a range of turns
rai history show S14 --turns 32 --tool-output # see that tool call's arguments and result
rai history search "deactivation"             # find turns by meaning or words
rai history search "Lundström" --exact --speaker writer
```

### Forgetting

```bash
rai history forget S14 --turns 3-7 --reason "off the record"
rai history forget S14 --reason "remove the whole session"
```

This removes the text and stored tool details from rai's history and search. It does **not** remove them from your project's git history (until you rewrite it) or from OpenCode's own storage; delete the session in OpenCode too if you want it gone there.

### Privacy

The history is stored in `.rai/ledger/history/`, which is committed with your project. It includes everything typed in rai's sessions and the tool calls made there, including their arguments and results. If you share the project, you share those too. `rai history forget` removes them from rai's history, but not from your git history or OpenCode's storage. OpenCode may also cut a very large tool result before rai sees it; the stored record says when that happened, and `rai history show --tool-output` prints it.

---

## Your sources

**Zotero.** Whatever matches your project's collection and tags is ingested: PDFs, EPUBs, HTML and so on. PDFs without enough readable text are flagged ("needs OCR"; run `ocrmypdf in.pdf out.pdf`, re-attach it in Zotero, and run `rai ingest`). `rai inspect KEY` shows the text rai extracted from a source with its page locations, which is the place to look if a page number seems wrong.

A Zotero item with no attachment, such as a book you read in print, is held as a bibliographic record ("held without text"). It can be cited, carries your reading status and your Zotero notes, and can be discussed, but rai cannot read or quote it. Attaching a PDF or EPUB in Zotero turns it into an ordinary source on the next `rai refresh`.

**Local files.** Put anything not in Zotero (your own notes, interview transcripts, fieldwork) in `sources-local/` (`.pdf`, `.epub`, `.html`/`.htm`/`.xhtml`, `.md`/`.markdown`, `.txt`) and run `rai ingest --local` or `rai refresh`. An optional sidecar beside the file, named after it with `.yaml` added (`interview-03.pdf.yaml` for `interview-03.pdf`), gives the title, authors, year, a `cite_key` and a `role`. It may also give a `doi` and `url`, which rai stores as identifiers for matching:

```yaml
title: Interview with a courier, March 2025
authors: [Fieldwork]
year: 2025
cite_key: interview03
role: primary
```

**Source roles.** A source's *role* decides how rai summarises it:

| Role | For | Summarised as |
| --- | --- | --- |
| `secondary` (usual for scholarship) | scholarship | an argument: thesis, structure, claims and evidence |
| `primary` | letters, archives, interviews, speeches, novels, newspaper articles of the period | what the text contains and how it presents things, not as an argument about something else |
| `theory` | works read for their concepts | with extra weight on concepts and precise definitions |
| `writer_notes` | your own writing | not summarised at all: your notes stay searchable, in your voice, are never presented as literature, and do not count toward reading-progress totals |

rai guesses from the Zotero item type (letters, manuscripts, interviews, documents, artworks, films, broadcasts, podcasts, statutes, bills, hearings, cases and newspaper articles count as primary), but you decide: tag the item `role:primary`, `role:secondary`, `role:theory` or `role:writer_notes` in Zotero, or set `role:` in a local sidecar. A newspaper article may be either, so tag it. Changing a source's role rebuilds its card. Marking something `writer_notes` removes the card it already had at the next `rai refresh`.

**Your reading trail.** By default (`[zotero] annotations = true`) rai also reads your Zotero highlights, margin comments and notes. A highlight is the source's wording you marked; your comments and notes are your own words. Agents cite them as "your note on p. 47 says...". Remember: they show you have looked at a source, but your reading status stays yours to declare.

**Adding works.** Add them to Zotero (the browser Connector, or "Add item by identifier"), then run `rai refresh`.

---

## Your drafts

Write in your own editor in `drafts/` (`.md`, `.markdown` or `.typ`), citing with your Better BibTeX keys: `[@ruiz2021platform, p. 4]` or `@ruiz2021platform[p. 4]`.

rai keeps up with your drafts in the background. Each time you **commit** a change under `drafts/`, a git hook runs `rai manuscript` and `rai brief`: it rebuilds the deterministic draft section index and citation list (no model calls), and rebuilds the briefing. If you do not commit, run `rai manuscript` yourself. Neither Peer nor Critic can edit a draft, and neither will offer replacement wording.

Because rai tracks which draft text each objection was made against, it can tell you when "the draft has changed since this was decided".

---

## Command reference

You will use a handful of these constantly and the rest rarely. Commands that run inside a project accept `--project PATH` (or `-p`) before the command to act on a project other than the one you are in; `rai new` uses `--path` instead.

**Every day**

| Command | What it does |
| --- | --- |
| `rai open` | Bring recent conversations in, rebuild the briefing, freeze `.rai/brief-frozen.md` for the session, and start OpenCode in the project |
| `rai refresh [--no-ingest] [--dry-run] [--all-stale]` | Bring new and changed material up to date: ingest sources, import recent conversations, index drafts, rebuild changed cards and maps, write waiting digests, and rebuild the briefing. Summaries out of date only because the reading/summarising model changed are deferred and reported; `--all-stale` rebuilds them too (history digests at most 20 per run). `--dry-run` shows what would be rebuilt now (and what would be deferred) from the current index and how many model calls it would make; new or changed sources are counted only after ingest runs |
| `rai status` | What is flagged or out of date, objections at a glance, the history's size and waiting digests, and how the tools are being used |

**Your records and history**

| Command | What it does |
| --- | --- |
| `rai show WHAT` | Print one of the project's records: `decisions`, `objections [--status unresolved]`, `reading`, `candidates [--status shortlisted\|maybe\|read\|dismissed\|possible_match] [--candidate C9] [--limit N]`, `sources [--limit N]`, `annotations [--source KEY] [--limit N]`, `brief`, `corpus_map`, `draft_index [--file DRAFT]`. `corpus_map` is a model-generated reading, not your own words. |
| `rai history list` | List earlier sessions, newest first |
| `rai history show S14 [--turns 30-40] [--tool-output]` | Show a session's digest or read its turns; when no digest covers the session yet, it points at the turns to read instead. `--tool-output` adds a tool call's stored arguments, result and error, and reports clipping or OpenCode truncation |
| `rai history search "query" [--exact] [--speaker writer]` | Search earlier conversations |
| `rai history sync [--reparse S14]` | Bring sessions in from OpenCode, or rebuild one. Reports sessions whose tool records predate the current format |
| `rai history digest [--max N] [--quiet-minutes N] [--dry-run] [--all-stale]` | Write or inspect the session digests; `--quiet-minutes 0` treats every ended session as ready. Digests out of date only because the summarising model changed are deferred by default; `--all-stale` rewrites them too (still at most `--max` per run) |
| `rai history forget S14 [--turns 3-7] [--reason TEXT]` | Remove text and tool records from the history and search |
| `rai audit` | List everything recorded as yours, who really wrote it, and where you said it |
| `rai check [FILES]` | Check every quotation in `reports/` and source cards against the real source text (exits non-zero if any quotation is missing or cannot be checked, such as a work held without text) |

**Your library**

| Command | What it does |
| --- | --- |
| `rai ingest [--local] [--dry-run] [--tag T ...] [--match any\|all] [--collection C] [--all] [--pdf-engine docling\|pymupdf]` | Read sources from Zotero (or `sources-local/`) into the search index |
| `rai reembed` | Recompute every vector (the library, its cards and the conversation history) from text rai already holds, after changing the embedding model or `embedding_dims`; nothing is re-read |
| `rai cards [KEY ...] [--all] [--notes-only] [--diff KEY]` | Build or rebuild source cards and relevance notes for new material and content changes (a changed source, source role, `project.md` or open questions, or draft citations; summaries out of date only because the model changed are deferred); `--all` rebuilds every card (with `--notes-only`, every relevance note); `--diff` shows what changed in a card; `--notes-only` redoes only the relevance notes (for example after editing open questions) |
| `rai map [--rebuild]` | Update the corpus map. Plain `rai map` always rebuilds when called (an explicit escape for a deferred corpus map); `--rebuild` also rewrites every theme |
| `rai refs KEY` | What a source cites, and which sources in your library cite it |
| `rai inspect KEY [--limit N]` | The text and page locations rai extracted from a source |

**Your drafts**

| Command | What it does |
| --- | --- |
| `rai manuscript [FILE]` | Rebuild the deterministic draft section index (headings, line/paragraph ranges, citations, opening text from the raw draft) and `citations.json`. No model calls. |
| `rai brief [--freeze]` | Rebuild the live briefing (`.rai/brief.md`); `--freeze` also updates `.rai/brief-frozen.md` for OpenCode |

**Setup and maintenance**

| Command | What it does |
| --- | --- |
| `rai new NAME [--title T] [--collection C] [--tag T] [--path P] [--no-git]` | Create a project |
| `rai doctor` | Check the main dependencies and say what to fix |
| `rai config` | Show every setting and whether `rai.toml` overrides it |
| `rai sync [--check] [--force]` | Regenerate the project's OpenCode files from your settings |
| `rai selftest [--slow] [--agents] [--only EXPR]` | Test your real setup end to end |
| `rai serve` | Runs rai's side of the connection to OpenCode. OpenCode starts it; you never need to |

---

## Troubleshooting

- **Run `rai doctor` first.** It checks the configured model providers and keys, Ollama, Pandoc, OpenCode and, when run in a project, Zotero, the Peer and Critic models and whether the project files are up to date, and says what to fix.
- **An agent model is rejected or an agent stops answering.** The provider behind `[agents] peer` or `critic` is not connected in OpenCode, or the model ID is wrong. Run `opencode models` to see what OpenCode can reach, fix `rai.toml`, then run `rai sync`.
- **An OpenCode Console free model fails in `rai refresh` or another command that uses the reading or summarising model.** Free-tier Console models only work inside OpenCode. Use a paid Console model, OpenCode Go, or Ollama for rai's own stages.
- **A `commandcode/…` model fails in `rai refresh`.** A 401 means the key was rejected — check `COMMANDCODE_API_KEY` (or `CMD_API_KEY`) in your env file. An "upgrade_required" 403 means your key's plan has no Provider API access (the $1 Go plan alone has none): use a plan with API access, or pay-as-you-go credits. A 400 saying the model must be called through `/messages` means you picked a Claude model, which rai's own stages do not support — choose a model serving `/chat/completions` (`rai doctor` accepts only those).
- **A Command Code call fails with a zero-retention (ZDR) error, or a bulk refresh stops partway through.** A ZDR 422 means no upstream with zero data retention was available for that model: retry later, or choose another model. If a bulk refresh stops because your subscription's 5-hour or weekly included-credit window is used up, wait for the window, or top up credits (top-ups are not window-limited); work already finished is kept, so rerunning resumes.
- **A source is flagged "needs OCR" / "low text".** The PDF has no readable text. Run `ocrmypdf in.pdf out.pdf`, re-attach the result in Zotero, and run `rai ingest`.
- **`rai status` says something is out of date.** Run `rai refresh` for changed content. If the summaries are out of date only because you changed the reading/summarising model, `rai refresh` reports them as deferred — run `rai refresh --all-stale` to rebuild them too (history digests at most 20 per run). Use `rai refresh --dry-run` first if you want to see the cost.
- **A commit's background refresh seems not to have run.** Check `.rai/logs/hook.log` for Python logs and `.rai/logs/hook.out` for command output; run `rai sync` if the hook is out of date.
- **Search results look wrong after changing the embedding model.** Run `rai reembed`. It recomputes every vector from text rai already holds; then `rai refresh` rebuilds the corpus map.
- **OpenCode rejects the project's configuration ("V2 permissions...").** You have OpenCode 1 on your path. Uninstall it and install version 2.
- **The first command in OpenCode says "No MCP servers configured".** ("MCP servers" is OpenCode's name for the connections to rai and the search tools.) OpenCode starts a background service on first use, and the connections come up about twenty seconds later. Wait and try again.
- **A long action times out (a deep read, or rebuilding a card for a very long book).** OpenCode cuts tool calls off after 15 minutes by default in rai's setup. For a card, run `rai cards KEY` in a terminal instead: the work already done is kept, so a rerun resumes. For a deep read, lower `[limits] deep_read_max_units` in `rai.toml`. If you have edited `opencode.jsonc` by hand and rai has a newer version, `rai sync` writes it beside the file as `opencode.jsonc.rai-new`; merge its `timeout` line.
- **An agent did not record something you decided.** Tell it again, then check with `rai show decisions` or `rai show objections`.
- **You moved the rai installation.** The project's generated files remember where it was: run `rai sync` inside the project.
- **Something in `.rai/` looks damaged.** Everything there except `.rai/ledger/` is derived or a cache and can be deleted; rai rebuilds or regenerates it as needed (`rai refresh` for most of it). Keep the ledger. The history lives under `.rai/ledger/history/`.
