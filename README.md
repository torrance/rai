# rai: a research assistant for non-fiction writers

rai helps you plan, research and test the argument of a piece of non-fiction (a book, a thesis, a long essay) while leaving the writing to you. You keep your sources in Zotero and write in your own editor. rai reads your sources, keeps track of what you have decided and thought, and gives you two AI conversation partners to work with:

- **Peer**, a research partner: it finds and reads passages in your library, plans with you, checks the claims in your drafts against your sources, and (only when you ask) looks for works outside your library.
- **Critic**, a sceptical reader: it reads a draft and presses the few objections a hard-nosed specialist would raise.

Neither of them writes your prose. They cannot edit your drafts, they will not suggest wording, and anything they say about your sources can be checked against the source's own text.

You talk to them in **OpenCode**, a chat application that runs in your terminal. rai is the part that sits behind it: it prepares your library so the agents can search it, and it remembers what you tell them.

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

On top of that index, a separate "reading" model builds some orientation material:

| What | What it is |
| --- | --- |
| **Source card** | A short summary of one source: what it argues, its structure, its key terms and claims, each pointing to a page. It exists so an agent can decide *which* sources and *which parts* are worth opening. |
| **Relevance note** | A few lines on how that source bears on each of your **open questions** (the list you keep in `project.md`). |
| **Corpus map** | A summary of the whole library: its main themes, where sources disagree, and which of your open questions are well covered or barely touched. |
| **Chapter notes and manuscript map** | The same idea for your own drafts: what each chapter argues, and the whole manuscript's shape. |
| **Claims list** | The factual and interpretive claims rai finds in each draft, each with a checking status (unchecked, supported, partly supported, contradicted, unsupported). |

All of this is written by AI models, so treat it as a **signpost, never as proof**. The rule rai follows throughout is: *maps point, sources prove.* Anything an agent tells you about what a source says should come from the source's own words, and quotations are checked against the real text before they are shown to you.

### 2. Everything an agent knows at the start of a session comes from one briefing

Agents have no memory of earlier conversations. What they have instead is the **briefing**: a short document (a few pages, kept to a fixed size) that rai compiles from your project and hands to the agent at the start of the session. It holds your thesis and open questions, a map of your drafts, what is in the library, what you have read, your most relevant working notes, unresolved objections, your decisions, where you left off last time, and any warnings (stale summaries, proposals waiting for you).

The briefing is rebuilt whenever something is recorded, and the agent sees the new version on its next turn. So when you tell Peer a decision and it says "recorded", the briefing the agents see has already changed.

### 3. Nothing is remembered unless it is recorded

The conversation itself is not stored as memory. Only what is recorded carries over to the next session, in three kinds:

- **What you have said**: your decisions, how you responded to each objection, which sources you have read, and which candidate works you added to your shortlist or maybe pile, or dismissed. These are recorded when you say them in chat.
- **Working notes**: a shared notebook of what you and the agents have worked out. Some notes are yours, some are the agents'; rai always keeps track of which.
- **Session summaries**: a short account of each conversation, written when you type `/wrap`.

The agents may offer a note, a reading candidate or a written report, but they add it only when you ask, agree or answer. An offer you don't answer records nothing, and a work may come up again later. [What rai remembers](#what-rai-remembers) covers these records in detail. The practical consequence is simple: **say your decisions in chat, answer the offers you want kept, and end a session with `/wrap`.**

### 4. Your words, sources' words, and a model's words are kept apart

rai labels everything by who said it, and the agents are told to respect the labels:

- **Your words**: `project.md`, your drafts, your recorded decisions and reading log, and your Zotero comments and notes. The agents treat these as authoritative. A Zotero highlight is the source's wording you marked, not your own prose.
- **A source's words**: passages read straight from a source, and quotations that rai has checked against the source's text.
- **A model's reading**: source cards, maps, chapter notes, claim checks, summaries from deep reads, the agents' own notes and objections. Useful for finding things, never evidence.

An agent is instructed not to mark something as yours unless you said it. `rai audit` lists every record labelled as yours and shows who really wrote it, and reports any that lack your words.

### 5. The agents work through a fixed set of actions

Inside OpenCode the agents can only do what rai allows. Both can search and read your library, read your notes, and record what you tell them. Neither can edit your drafts or anything inside `.rai/`. Peer can write plans and research reports into `reports/` only when you ask or approve, and keep working notes when you ask or agree; Critic can save feedback to `reports/feedback/` when you ask or agree. Peer searches the web and scholarly databases only when you ask; Critic may also look outside to sharpen an objection.

### Quick guide: when do I run what?

| Situation | What to do |
| --- | --- |
| Start working | `rai open` |
| You decided something, answered an objection, or read a source | Just say so in chat; the agent records it |
| You want an idea kept | Tell Peer to remember it, or run `/remember` |
| Finishing a session | `/wrap` |
| You added or changed sources in Zotero | `rai refresh` |
| You changed the thesis, reader, open questions or scope notes in `project.md` | `rai refresh` |
| You edited a draft | Commit it (rai updates in the background), or `rai manuscript` |
| Peer or `rai status` says proposals are waiting | `/tend` (or `rai tend`) |
| You want to know what is out of date | `rai status` |
| You want to check what a refresh will cost before running it | `rai refresh --dry-run` (from the current index) |
| A session ended without `/wrap` | `rai status`, then `rai wrap --from-session ID` |

---

## Setting up

You do this once per machine. rai splits heavy work (computing search embeddings) from the rest. All chat stages run through OpenCode Go; the embeddings model runs on Ollama. The machine you write on needs OpenCode, Zotero, Pandoc and a few small tools; the embeddings model can run on the same machine or on a more powerful one you can reach over the network.

### 1. System tools

```bash
sudo apt install git pandoc
curl -LsSf https://astral.sh/uv/install.sh | sh
```

### 2. Ollama (for search embeddings)

Ollama is a program that runs AI models on a computer you control. rai uses it only for search embeddings: it turns passages into the numeric "meaning fingerprints" that make search-by-meaning work. Install it on this machine or on a more powerful one, then:

```bash
ollama pull qwen3-embedding:8b-q4_K_M
```

If Ollama runs on another machine, point rai at it with `[ollama] host` (for example through an SSH port forward: `ssh -N -L 11435:127.0.0.1:11434 you@ollama-server`). Ollama is not used for chat; the chat models run through OpenCode Go.

### 3. rai itself

Clone the rai repository wherever you keep programs, then install its dependencies:

```bash
cd /path/to/rai
uv sync
alias rai='uv run --project /path/to/rai rai'   # add to your shell profile
```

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
| `OPENCODE_API_KEY` (or `OPENCODE_GO_API_KEY`) | The OpenCode Go models rai and the agents use |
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
rai doctor                         # checks OpenCode Go models and key, Ollama embeddings, Pandoc, OpenCode and, in a project, Zotero and project-file drift
rai config                         # shows every setting in force and whether rai.toml overrides it
rai selftest                       # tries your real services end to end
rai --project /path/to/my-essay selftest --slow --agents    # also runs a real pipeline and real agent sessions
```

`rai doctor` is the one to run first, and again whenever something stops working: it says what to fix.

---

## Configuration

rai has built-in defaults. Each project has one `rai.toml`; a setting left out of it uses the built-in default, so you only write what differs. Run `rai config` to see every setting in force, including the built-in defaults and the values `rai.toml` overrides.

Secrets never go in `rai.toml`. They live in two files: a project's `.env` and the user-level `env` file. They are found with this priority: your shell's environment, then the project's `.env`, then `${XDG_CONFIG_HOME:-$HOME/.config}/rai/env`. rai does not read `.env` files from a project's parent folder or from the rai installation. Two non-secret environment overrides exist: `RAI_OLLAMA_HOST` changes the Ollama embedding host, and `RAI_LOG_NAME` changes the log file name (the post-commit hook uses it for `hook.log`).

### The models

rai uses a separate model for each job, so you can spend where it matters. All chat stages use OpenCode Go, written `opencode-go/model`. The embedding model runs on Ollama, written `ollama/model`.

| Setting | Default | What it does |
| --- | --- | --- |
| `[models] reading` | `opencode-go/deepseek-v4.1-flash` | Reads your sources when building source cards, and does the bounded "deep reads" Peer or Critic asks for |
| `[models] summarising` | `opencode-go/deepseek-v4.1-flash` | Writes the combined card, relevance notes, the corpus and manuscript maps, and the tidy-up proposals for your notes |
| `[models] research` | `opencode-go/deepseek-v4.1-flash` | The model behind **Peer** |
| `[models] sparring` | `opencode-go/gemini-4-argon` | The model behind **Critic** |
| `[models] embedding` | `ollama/qwen3-embedding:8b-q4_K_M` | Turns passages into searchable meaning fingerprints (`embedding_dims = 4096`) |
| `[ollama] host` | `http://127.0.0.1:11434` | Where rai finds Ollama for embeddings |

If you change `research`, `sparring`, the `[opencode]` or `[scout]` sections, run `rai sync` so the project's OpenCode files follow (see [below](#what-rai-sync-does)). If you change the embedding model or `embedding_dims`, run `rai ingest --reembed` to recompute the search index.

Other settings you may meet: `[scout] paper_sources` (which scholarly databases the paper search may use; the default leaves out science and computing sources that crowd out social science and humanities results), and `[limits]` (for example `deep_read_max_units`, how many chapters of a book one deep read may open, default 3; and `unit_read_workers`, how many unit reads may run at once in card builds and deep reads, default 4).

### Per-project settings (`rai.toml`)

Every project has one `rai.toml`, written by `rai new`. It contains the project's own settings and, as comments, the built-in default for every optional setting:

- `[project]`: `name` (short label shown in messages) and `title`.
- `[zotero]`: which Zotero items belong to this project.
  - `collection`: the exact (case-sensitive) name of a Zotero collection.
  - `tags` and `tag_match`: Zotero tags, matched as `"any"` or `"all"`. If you set both a collection and tags, an item must match both. If you set neither, `rai refresh` skips Zotero (handy if you only use `sources-local/`); plain `rai ingest` needs a scope, `--all`, or `--local`.
  - `data_dir` and `api`: where Zotero keeps its files (default `~/Zotero`) and its local address. You rarely change these.
  - `annotations`: whether rai also reads your highlights and notes from Zotero (default `true`).
- `[drafts]`: `dir`, where your drafts are (default `drafts`). Leave it as it is unless you also change the agents' permissions.
- Optional overrides, commented out in the file: `[models]`, `[ollama]`, `[opencode]`, `[scout]` and `[limits]`. Uncomment only what this project needs; anything left commented follows rai's built-in default. Settings are per project: another project needs its own copy of an override.

### What `rai sync` does

Several files in each project are generated by rai from your settings: `opencode.jsonc` (OpenCode's configuration), `AGENTS.md` (the agents' house rules), `.opencode/` (the agents and slash commands) and `.githooks/post-commit`. `rai sync` brings them up to date. If you have edited one by hand, rai keeps your edits; when it has a newer version, it writes that beside the file as `<file>.rai-new` for you to merge (or use `rai sync --force` to overwrite). An agent file's `model:` line is the one exception: rai updates it in place. `rai sync --check` only reports what is out of date.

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
   - **Open questions**: the questions the project must answer, one per line. rai relates *every* source to these, and the corpus map reports how well your library covers each. Give each a short name in square brackets, such as `- [q-autonomy] How free are riders to refuse work?`. The name is what notes and maps link to, and it survives you reordering the list. Keep them current: a question you do not list is a question rai cannot see.
   - **Scope notes**: what is in and out.

   Changes to the thesis, reader, open questions or scope notes cause rai to redo the relevance notes. Changes to the outline do not.
4. **Index and summarise your library:**
   ```bash
   rai ingest --dry-run      # lists what would be ingested
   rai refresh --dry-run     # shows what would be rebuilt from the current index, and roughly how many model calls
   rai refresh
   ```
   `rai refresh` does everything in order: reads new or changed sources into the index, maps your drafts, builds source cards and relevance notes for anything out of date, updates the corpus map, proposes note tidy-ups if needed, and rebuilds the briefing. The first run on a large library takes a while and makes many model calls. It is safe to interrupt and run again: finished work is kept.
5. **Start working:**
   ```bash
   rai open
   ```

---

## A working session

`rai open` rebuilds the briefing and starts OpenCode in your project. It also prints what has changed since your last wrapped session (sources ingested, notes rebuilt, tidy-up proposals and questions waiting) and, if `rai status` has found any, how many earlier sessions ended without `/wrap`.

OpenCode starts with **Peer**. Switch to **Critic** with `/agents` or Shift+Tab, and start a fresh session with `/new` when you do (the two partners work from different instructions, and a fresh session keeps each fast and uncluttered). The first time you start OpenCode in a while, its tools can take around twenty seconds to connect.

In the session you just talk. Some things happen because you say them:

> "Keep the Weber comparison in chapter 2." → recorded as a decision (`D1`)
> "I've read chapters 1 and 2 of Smith." → recorded in your reading log
> "O3 is fine, don't raise it again." → objection `O3` is marked dismissed
> "Add the Smith paper to my shortlist." → candidate `C4` is added
> "Put C5 on the maybe pile; don't show me C6 again." → recorded on the reading list

and some because you use a slash command:

| Command | When to use it |
| --- | --- |
| `/wrap` | At the end of a session. Records any decisions you voiced but did not record, writes a summary of the session, and offers to keep up to three ideas as notes. |
| `/remember` | When an idea from the conversation is worth keeping as a working note. |
| `/tend` | To review proposed tidy-ups to your notes (see [Tidying your notes](#tidying-your-notes)). |
| `/check-claims drafts/ch1.md` | To check the claims in a draft against your library. |

An agent may offer a reading candidate, a note or a report, but it does not record or write one until you answer, ask or agree. An offer you don't answer records nothing. Every agent confirms what it records in one line ("Recorded: O3 dismissed"). If it does not say so, it did not record it: ask again.

---

## Working with Peer

Peer is your research partner. It starts every session already knowing your thesis, open questions, the shape of your library and drafts, your decisions and your notes, and it says where you left off.

### What to ask it

- **Orient yourself:** "What does my library say about deactivation?", "Which of my open questions are weakest?", "Which sources are worth reading in full for q-autonomy, and which sections?"
- **Read closely:** "What does Ruiz say about ratings on pp. 80-95?" Peer finds the passages, reads them, and shows exact quotations with page references (each checked against the source's real text).
- **Compare and plan:** "Does my outline cover everything in the corpus map?", "Where is the argument thin?", "What would a reader expect me to cite here?"
- **Talk it through:** Peer will brainstorm freely, but for a hard critique of a draft it points you to Critic.
- **Look outside, when you want to:** "Find scholarship that disagrees with this", "Who cites this book?" Peer does not go looking outside your library, drafts and notes unless you ask it to; reading a work you point it to, or one a held text cites, is not a search.

### How Peer reads

Understanding this helps you ask better questions.

1. **Searching.** Peer searches your passages by meaning and by exact words. It can also search the source cards, which is how it finds *which* sources are about a topic before opening them.
2. **Reading passages.** For a specific point, it reads the text around the best hits, with page locations.
3. **Deep reads.** For a broad question over a whole book (or a long outside text), reading everything would swamp the conversation. So Peer asks rai for a **deep read**: a separate reading model opens the few chapters most likely to answer the question (it decides from the source cards and a search), reads them in full, and returns a synthesis and the key passages. The result says which chapters it read and which it skipped, so you can ask Peer to read another. If one chapter cannot be read, the rest of the reading is kept and the failed chapter is reported as skipped. The synthesis is a model's reading; only the passages marked verified are the source's own words.
4. **Verifying.** Before Peer quotes anything, it checks the wording against the source. If it finds the passage is worded slightly differently, it uses the real wording.

### Going outside the library

Only when you ask, Peer can search the web and scholarly databases and follow citation chains (who a work cites, who cites it). It presents each assessed work in chat with its authors, year, venue, reference, how much of it Peer actually read, and a recommendation: which parts to read, and why. Peer does not record a work until you answer.

The reading list in `reports/reading-list.md` holds the works recommended to you, wherever they are: in your library, not yet acquired, or held only in print. It is not a backlog. A work is listed only when you say so: "add this to my shortlist", "put this on the maybe pile", or "don't show me this again"; an offer you don't answer records nothing, and a work that seems irrelevant now may come up again later.

- A recommended work you do not hold is marked **Not in your library**.
- A recommended work you already hold keeps its place on the list and is marked **In your library** with the library's title, authors and year. Add a held work by its cite key.
- Reading is recorded against the recommendation. "I've read chapter 2 of Lafont" keeps the work on the shortlist and shows `read so far: ch. 2`. When you have read the whole work or the part recommended for it, it moves to **Read** with what you read, when, and why it was recommended. Read works stay there.
- A work held only in print can be marked read by its `C` id ("I've read C21").
- Ask "what should I read next?" and Peer uses your shortlist, with works in progress first, whether or not you hold them.
- "Drop C14, I don't need it" moves it to **Not shown again** as one compact line; the full record stays in your ledger and in `rai show candidates --status dismissed`.

Matching uses a shared DOI, URL, OpenAlex identifier or ISBN, or for books with no shared identifier, the title and first two authors; years are ignored, so editions match. If a listed work's title is close to something in your library but rai cannot be certain, it is shown as a possible match, and an agent will ask you whether it is the same work. Your answer decides, and you can overturn any match, automatic or confirmed, in chat. Dismissed works are not offered possible matches. A candidate record is a prior assessment, not memory: if you ask Peer about the work in a later session, it re-reads it before discussing its content. rai never adds anything to Zotero. To bring a shortlisted or maybe-pile work into your library, add it to Zotero yourself and then run `rai refresh`: from then on it is an ordinary source.

For works in your own library there is also `rai refs KEY`, which uses the footnotes and bibliographies rai has already read to list what a source cites and which other sources in your library cite it (with the page). It works well for books and chapters the online databases cover poorly. The matches are heuristic (by DOI, or by a close title and year), so treat them as leads.

### Checking your claims

`/check-claims drafts/ch1.md` has Peer go through the unchecked claims in that draft. For each one it searches the library, reads the evidence, verifies any exact wording, and records a status: supported, partly supported, contradicted or unsupported. A status says what the *library* shows, not whether your argument is right. Claims whose wording changed a little since they were last checked are marked for a second look. `rai status` shows the counts, and `rai show claims` lists them.

### What Peer writes

Short answers stay in the chat. If you ask for a report, or accept Peer's offer to write one, substantial cited findings go to `reports/research/` and longer plans to `reports/plans/`. Peer says where it saved them. It does not write a report or plan on its own initiative. It may propose edits to `project.md` in the chat, but makes them only after you approve each one.

---

## Working with Critic

Critic's job is to disagree with you usefully.

1. Ask it to stress-test a draft: "Critique `drafts/02-argument.md`."
2. Critic reads the whole draft and its chapter note, and first checks what is already settled: objections you dismissed (it will not raise them again), objections you answered (it looks again only if the paragraph has changed since), and your decisions. It reads your notes but cannot change them. It may check a factual claim or look for the strongest opposing view in your library or, if it helps, outside.
3. It raises **at most five** objections, most important first. Each gets an id (`O1`, `O2`, ...) and a paragraph range, for example "O12 (para 14): the survey is from 1958". It says when an objection is its own judgement rather than something the sources show.
4. You respond in chat, and Critic records your response:

   | You say | Recorded as |
   | --- | --- |
   | "O12 is fine, don't raise it again" | **dismissed** |
   | "I'll fix O13 later" | **will address** (Critic reminds you later) |
   | "I've dealt with O14" | **answered** |
   | "Reopen O12" | **open** again |

   The objection stays Critic's; what you made of it is recorded as yours.
5. Critic never edits your drafts, never suggests wording, and cannot create working notes apart from the session summary it records at `/wrap`. At the end, `/wrap` records the session; to keep an idea as a working note, switch to Peer and use `/remember`.

If you want the feedback kept, ask: Critic saves it to `reports/feedback/<draft>.md`. `rai show objections --status unresolved` lists every objection that is still open or that you promised to address.

---

## What rai remembers

### The picture

Think of rai's memory as three things sitting beside your sources:

| What | What it holds | How it gets there | See it |
| --- | --- | --- | --- |
| **Your record** | Decisions (`D1`, ...), your responses to objections (`O1`, ...), your reading log, your shortlist and maybe pile, and works you dismissed (`C1`, ...) | You say it in chat and the agent records it, in your words | `rai show decisions`, `objections`, `reading`, `candidates` |
| **Working notes** (`K1`, ...) | Ideas worth keeping: what you have worked out, tensions, how a source bears on a question, threads to return to | `/remember`, the end of `/wrap`, `rai note add`, or a tidy-up you approve | `rai show notes`, `rai show note K7`, the `reports/memory/` folder |
| **Session summaries** | What each session covered, which ideas emerged and whose they were, and where you left off | `/wrap` | `rai show sessions` |

An id's letter tells you what it is: **D** decision, **O** objection, **C** candidate work, **K** working note, **T** a proposed tidy-up. Agents refer to things by these ids and so can you ("revisit K7", "withdraw D2").

Everything is kept in a plain-text log inside the project, in `.rai/ledger/`. It is an append-only history: nothing is ever overwritten, so you can always see how a note changed (`rai show note K7 --history`). Your project's git repository tracks this folder (and nothing else in `.rai/`), so committing your project backs up your memory. Everything else in `.rai/` is derived or a cache that rai can rebuild or regenerate, so if it is ever damaged you can delete it; the ledger is the one part to protect.

### Your record: say it and it is recorded

The agents are told to record only what you actually said, and to put your own words alongside the record. They are told never to log their own suggestions as your decisions. Useful things to know:

- **Decisions.** Say a decision plainly ("we're centring chapter 2 on deactivation"). To withdraw one: "withdraw D2". Recent decisions are in every briefing (up to 25, fewer when space is tight); `rai show decisions` lists them all, and the agents are told to check the full list before reopening a settled point.
- **Reading.** Your reading log says which sources you have read, and how much ("chapter 2 only"). Only you set it: agents have no reading status of their own and will not assume you have read something you have not told them. Your highlights and comments in Zotero show you have *looked* at a source, but they do not count as having read it.
- **Objections and candidates.** See Critic and Peer above.

### Working notes

A working note has a short title, a one- or two-sentence gist (its *abstract*, which is what appears in the briefing and in search), a free-form body, and optionally the sources and evidence it rests on and links to other notes, decisions or open questions. There are four kinds, though you rarely need to choose:

- a **concept note**: something you have come to understand about the material;
- a **tension**: two things that pull against each other;
- a **source bridge**: how a source bears on your questions, or on another source;
- a **thread**: a line of enquiry to come back to.

Notes are *prior thinking, not evidence*. The agents use them to avoid starting cold, never to prove something about a source.

**Whose idea is it?** Every note carries an author, and rai is strict about it:

- A note is **yours** only if you voiced the idea (and an agent saved it with your words), or you wrote it yourself.
- Agents may **add to** your notes but not rewrite or retitle them. Their additions are marked ("Added by peer (2026-12-02)").
- If an agent's note is one you agree with, you can say so: it then records that you reviewed it, but it **stays the agent's** unless you say it is yours.
- An agent cannot archive your note unless you say so, and tidy-ups never merge your notes into another.

**Keeping notes.** Ask Peer to remember something ("remember that"), or type `/remember` and it proposes one to five notes, each marked **(yours)** or **(mine)**: *yours* are your ideas, *mine* are Peer's own synthesis. Correct or drop any of them. Peer never creates notes on its own initiative. You can also write directly:

```bash
rai note add            # opens your editor ($EDITOR); the note is yours
rai note edit K7        # edit a note; if it is an agent's, you are asked whether it becomes yours
rai note archive K7 --note "superseded by K12"
```

Archiving takes a note out of search and the briefing but keeps it in history.

**Reading your notes outside rai.** `reports/memory/` holds a browsable, regenerated copy of your notes and decisions: one file per note, an index, and a decisions page, with links between related notes (it opens nicely in Obsidian or any Markdown viewer). It is for reading: edits made there are overwritten. Use `rai note edit` to change a note. rai only removes files it wrote, so your own files in that folder are safe, and `rai status` mentions any it finds.

### Session summaries and `/wrap`

`/wrap` is how a session becomes memory. The agent first records any decision, disposition or reading status you voiced but it had not yet recorded; then it writes a summary (a short title, what was discussed, any new understandings with whose idea each was, and where you left off) and offers up to three ideas to keep as notes. The next session opens with a sentence about where you left off.

You can use `rai show sessions` to read past summaries; each shows the OpenCode session it came from. (The wrap itself cannot know that, so rai links the two the next time you run `rai status` or `rai open`.) Summaries older than 45 days can be folded, a month at a time, with `rai tend --rollup-episodes` (a month needs at least two; nothing is lost, and the originals stay in history).

**If a session ended without `/wrap`**, no session summary was recorded; decisions and reading statuses recorded during the session still stand. `rai status` lists such sessions (and `rai open` then reminds you). To recover one:

```bash
rai wrap --from-session latest     # the newest substantial, finished, unrecorded session that did not run /wrap
rai wrap --from-session ID         # a specific one (rai status shows the ids)
```

With `--from-session`, rai reads the conversation back from OpenCode and has a model write the summary; `--from-file` reads a transcript you supply. That summary is labelled as written by a model, not by you. If you appeared to decide something, rai does not record it: it queues a question for you ("you said X; should I record that as a decision?") with your own words quoted, for you to answer in a later session.

### Tidying your notes

Over time notes overlap: two notes make the same point, or a new source changes what an old note says. rai watches for this and, after a `/wrap` or a `rai refresh`, may *propose* tidy-ups. You will see "N proposals waiting" in the briefing, in `rai open` and in `rai status`. A proposal is one of:

- **create** a new note (for example one that draws several together);
- **revise** a note (you see exactly what would change);
- **merge** overlapping notes into one (the originals stay in history, and their sources and checked quotations carry over, so nothing is lost);
- **ask you a question** (it changes nothing; it exists because a model can notice something but cannot decide for you).

**Nothing changes until you approve it.** Proposals never touch your own notes' wording and never merge your notes away. Review them in chat with `/tend` (Peer shows each in full and applies only the ones you confirm), or from the terminal:

```bash
rai tend                         # list the waiting proposals (T1, T2, ...) in full
rai tend --approve T1 --skip T2  # decide individually
rai tend --approve-all           # show them, ask to confirm, then apply all note changes; questions stay
rai tend --dismiss               # throw the whole batch away
```

### Checking who said what

`rai audit` lists every record labelled as yours, who actually authored it, who recorded it, and what you said at the time. It exits with an error (and says why) if a decision or note carries your name without your words behind it, if one of your notes has been altered, or if the ledger is unreadable; candidate decisions and objection dispositions without a quote are listed for review. It is a good thing to run before you rely on the record, for example before sharing your project.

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
| `writer_notes` | your own writing | not summarised at all: your notes stay searchable, in your voice, and are never presented as literature |

rai guesses from the Zotero item type (letters, manuscripts, interviews, documents, artworks, films, broadcasts, podcasts, statutes, bills, hearings, cases and newspaper articles count as primary), but you decide: tag the item `role:primary`, `role:secondary`, `role:theory` or `role:writer_notes` in Zotero, or set `role:` in a local sidecar. A newspaper article may be either, so tag it. Changing a source's role rebuilds its card. Marking something `writer_notes` removes the card it already had at the next `rai refresh`.

**Your reading trail.** By default (`[zotero] annotations = true`) rai also reads your Zotero highlights, margin comments and notes. A highlight is the source's wording you marked; your comments and notes are your own words. Agents cite them as "your note on p. 47 says...". Remember: they show you have looked at a source, but your reading status stays yours to declare.

**Adding works.** Add them to Zotero (the browser Connector, or "Add item by identifier"), then run `rai refresh`.

---

## Your drafts

Write in your own editor in `drafts/` (`.md`, `.markdown` or `.typ`), citing with your Better BibTeX keys: `[@ruiz2021platform, p. 4]` or `@ruiz2021platform[p. 4]`.

rai keeps up with your drafts in the background. Each time you **commit** a change under `drafts/`, a git hook runs `rai manuscript` and `rai brief`: it re-reads the changed draft, updates its chapter note and its list of claims (carrying over the status of claims whose wording has barely changed), and rebuilds the briefing. If you do not commit, run `rai manuscript` yourself. Neither Peer nor Critic can edit a draft, and neither will offer replacement wording.

Because rai tracks which draft text each objection and claim check was made against, it can tell you when "the draft has changed since this was decided".

---

## Command reference

You will use a handful of these constantly and the rest rarely. Commands that run inside a project accept `--project PATH` (or `-p`) before the command to act on a project other than the one you are in; `rai new` uses `--path` instead.

**Every day**

| Command | What it does |
| --- | --- |
| `rai open` | Rebuild the briefing and start OpenCode in the project |
| `rai refresh [--no-ingest] [--dry-run]` | Bring everything up to date: ingest sources, map drafts, rebuild stale cards and maps, stage note tidy-ups, rebuild the briefing. `--dry-run` shows what would be rebuilt from the current index and how many model calls it would make; new or changed sources are counted only after ingest runs |
| `rai status` | What is flagged or out of date, claims and objections at a glance, tidy-ups waiting, sessions that ended without `/wrap`, and how the tools are being used |
| `rai tend [--approve ID ...] [--skip ID ...] [--approve-all [--yes \| -y]] [--dismiss] [--rollup-episodes [--older-than N]]` | Review and apply proposed note tidy-ups; `--approve-all` leaves `ask_writer` questions for you; `--rollup-episodes` folds old session summaries into one per month |

**Your notes and records**

| Command | What it does |
| --- | --- |
| `rai note add` / `edit ID` / `archive ID [--note WHY]` | Write, edit or archive a working note of your own |
| `rai show WHAT` | Print one of the project's records: `decisions`, `objections [--status unresolved]`, `reading`, `candidates [--status shortlisted\|maybe\|read\|dismissed\|possible_match]`, `notes [--status all] [--source KEY] [--limit N]`, `note ID [--history]`, `sessions [--limit N]`, `claims`, `sources`, `annotations [--source KEY] [--limit N]`, `pairings` (connections across your literatures), `pending_tend`, `brief`, `corpus_map`, `manuscript_map`, `chapter_note --file DRAFT` |
| `rai wrap --from-session ID` (or `latest`) / `--from-file FILE` | Recover a session that ended without `/wrap` |
| `rai audit` | List everything recorded as yours and who really wrote it |
| `rai check [FILES] [--all]` | Check every quotation in `reports/`, source cards and notes against the real source text |

**Your library**

| Command | What it does |
| --- | --- |
| `rai ingest [--local] [--reembed] [--dry-run] [--tag T ...] [--match any\|all] [--collection C] [--all] [--pdf-engine docling\|pymupdf]` | Read sources from Zotero (or `sources-local/`) into the search index. `--reembed` recomputes the index after changing the embedding model or `embedding_dims` |
| `rai cards [KEY ...] [--all] [--notes-only] [--diff KEY]` | Build or rebuild source cards and relevance notes; `--diff` shows what changed in a card; `--notes-only` redoes only the relevance notes (for example after editing open questions) |
| `rai map [--rebuild]` | Update the corpus map |
| `rai refs KEY` | What a source cites, and which sources in your library cite it |
| `rai inspect KEY [--limit N]` | The text and page locations rai extracted from a source |

**Your drafts**

| Command | What it does |
| --- | --- |
| `rai manuscript [FILE] [--force]` | Re-read changed drafts: chapter notes, claims, manuscript map |
| `rai brief` | Rebuild the briefing |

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

- **Run `rai doctor` first.** It checks the OpenCode Go key and models, Ollama embeddings, Pandoc, OpenCode and, when run in a project, Zotero and whether the project files are up to date, and says what to fix.
- **A source is flagged "needs OCR" / "low text".** The PDF has no readable text. Run `ocrmypdf in.pdf out.pdf`, re-attach the result in Zotero, and run `rai ingest`.
- **`rai status` says notes are stale.** Run `rai refresh`. Use `rai refresh --dry-run` first if you want to see the cost.
- **A commit's background refresh seems not to have run.** Check `.rai/logs/hook.log` for Python logs and `.rai/logs/hook.out` for command output; run `rai sync` if the hook is out of date.
- **Search results look wrong after changing the embedding model.** Run `rai ingest --reembed`.
- **OpenCode rejects the project's configuration ("V2 permissions...").** You have OpenCode 1 on your path. Uninstall it and install version 2.
- **The first command in OpenCode says "No MCP servers configured".** ("MCP servers" is OpenCode's name for the connections to rai and the search tools.) OpenCode starts a background service on first use, and the connections come up about twenty seconds later. Wait and try again.
- **A long action times out (a deep read, or rebuilding a card for a very long book).** OpenCode cuts tool calls off after 15 minutes by default in rai's setup. For a card, run `rai cards KEY` in a terminal instead: the work already done is kept, so a rerun resumes. For a deep read, lower `[limits] deep_read_max_units` in `rai.toml`. If you have edited `opencode.jsonc` by hand and rai has a newer version, `rai sync` writes it beside the file as `opencode.jsonc.rai-new`; merge its `timeout` line.
- **An agent did not record something you decided.** Tell it again, or run `/wrap`, then check with `rai show decisions` or `rai show objections`.
- **Proposals are piling up.** Run `/tend` with Peer or `rai tend` in a terminal and approve, skip or dismiss them.
- **A session closed without `/wrap`.** `rai status` shows it; recover it with `rai wrap --from-session ID`.
- **You moved the rai installation.** The project's generated files remember where it was: run `rai sync` inside the project.
- **Something in `.rai/` looks damaged.** Everything there except `.rai/ledger/` is derived or a cache and can be deleted; rai rebuilds or regenerates it as needed (`rai refresh` for most of it). Keep the ledger.
