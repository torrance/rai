"""The `rai` command line. Run `rai --help` or `rai <command> --help`."""

from __future__ import annotations

import difflib
import logging
import os
import re
import shutil
import subprocess
from pathlib import Path
from typing import Annotated, Any

import httpx
import typer

from .config import (
    CHAT_STAGES,
    EMBED_STAGE,
    HARNESS_ROOT,
    OPENCODE_GO_API_KEY_ENVS,
    OPENCODE_MODELS_URLS,
    TEMPLATE_DIR,
    ConfigError,
    Project,
    describe,
    global_env_file,
    load_defaults,
    load_project,
    ollama_host,
    opencode_go_key,
    parse_ref,
)
from .logs import setup_logging
from .notes import read_notes
from .render import render, sync_project, template_values

app = typer.Typer(
    no_args_is_help=True,
    add_completion=False,
    help="rai: a local research and writing harness. Your prose stays yours.",
)
_state: dict[str, Path | None] = {"project": None}

ProjectOpt = Annotated[
    Path | None,
    typer.Option(
        "--project",
        "-p",
        help="Project folder. Default: the project containing the current directory.",
    ),
]


@app.callback()
def main(project: ProjectOpt = None) -> None:
    _state["project"] = project


def _project() -> Project:
    try:
        project = load_project(_state["project"])
    except (FileNotFoundError, ConfigError) as exc:
        typer.secho(str(exc), fg="red")
        raise typer.Exit(1) from exc
    project.ensure_dirs()
    setup_logging(project, "rai.log")
    return project


def say(message: str) -> None:
    typer.echo(message)


OPENCODE_INSTALL = (
    "OpenCode 2 is needed: the project files use its config format. Install it with\n"
    "     curl -fsSL https://opencode.ai/v2/install | bash\n"
    "     or: npm install -g @opencode/cli\n"
    "     (the opencode.ai/install script and the opencode-ai package install\n"
    "     OpenCode 1, which rejects these projects; remove it first)"
)


def _opencode_info() -> tuple[bool, int | None, str]:
    """Whether `opencode` is on PATH, its major version, and the version text."""
    binary = shutil.which("opencode")
    if binary is None:
        return False, None, ""
    try:
        proc = subprocess.run(
            [binary, "--version"],
            capture_output=True,
            text=True,
            timeout=30,
            check=False,
        )
    except (OSError, subprocess.TimeoutExpired):
        return True, None, ""
    match = re.search(r"(\d+)\.\d+\.\d+", proc.stdout + proc.stderr)
    if match is None:
        return True, None, ""
    return True, int(match.group(1)), match.group(0)


# new -------------------------------------------------------------------------
@app.command()
def new(
    name: Annotated[
        str, typer.Argument(help="Folder name, e.g. platform-labour-review")
    ],
    title: Annotated[str, typer.Option(help="Human-readable title")] = "",
    collection: Annotated[str, typer.Option(help="Zotero collection to draw on")] = "",
    tag: Annotated[
        list[str] | None, typer.Option(help="Zotero tag to draw on (repeatable)")
    ] = None,
    path: Annotated[
        Path | None, typer.Option(help="Create the project here instead of ./<name>")
    ] = None,
    git: Annotated[bool, typer.Option(help="Initialise a git repository")] = True,
) -> None:
    """Create a new project from the template."""
    target = (path or Path.cwd() / name).resolve()
    if target.exists() and any(target.iterdir()):
        typer.secho(f"{target} already exists and isn't empty.", fg="red")
        raise typer.Exit(1)
    try:
        settings = load_defaults(load_env_file=False)
    except ConfigError as exc:
        typer.secho(str(exc), fg="red")
        raise typer.Exit(1) from exc
    values = template_values(
        settings,
        name=name,
        title=title or name.replace("-", " ").capitalize(),
        collection=collection,
        tags=tag or [],
    )
    for src in TEMPLATE_DIR.rglob("*"):
        rel = src.relative_to(TEMPLATE_DIR)
        dest = target / rel
        if src.is_dir():
            dest.mkdir(parents=True, exist_ok=True)
            continue
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_text(render(src.read_text(encoding="utf-8"), values), "utf-8")
        if rel.parts[0] == ".githooks":
            dest.chmod(0o755)
    project = load_project(target)
    project.ensure_dirs()
    sync_project(project)  # records the generated files, so later syncs are safe
    if git and shutil.which("git"):
        subprocess.run(["git", "init", "-q"], cwd=target, check=False)
        subprocess.run(
            ["git", "config", "core.hooksPath", ".githooks"], cwd=target, check=False
        )
    typer.secho(f"Created {target}", fg="green")
    say("Next: edit project.md and rai.toml, then run `rai refresh` inside it.")


# doctor ----------------------------------------------------------------------
def _ok(label: str, good: bool, fix: str = "") -> bool:
    mark = typer.style("ok  ", fg="green") if good else typer.style("FIX ", fg="red")
    typer.echo(f"{mark} {label}" + ("" if good or not fix else f"\n     {fix}"))
    return good


def _env_hint(project: Project | None) -> str:
    paths = [str(global_env_file())]
    if project is not None:
        paths.insert(0, str(project.root / ".env"))
    return " or ".join(paths) + ", or your shell environment"


@app.command()
def doctor() -> None:
    """Check every dependency and say what to fix."""
    try:
        project: Project | None = load_project(_state["project"])
        settings = project
    except FileNotFoundError:
        project = None
        try:
            settings = load_defaults()
        except ConfigError as exc:
            typer.secho(f"Settings problem: {exc}", fg="red")
            raise typer.Exit(1) from exc
    except ConfigError as exc:
        typer.secho(f"Settings problem: {exc}", fg="red")
        raise typer.Exit(1) from exc
    host = ollama_host(settings)
    chat_refs = [
        (stage, parse_ref(getattr(settings.models, stage), field=f"[models] {stage}"))
        for stage in CHAT_STAGES
    ]
    embedding_ref = parse_ref(
        settings.models.embedding, field=f"[models] {EMBED_STAGE}"
    )
    source = "this project's rai.toml" if project else "rai's built-in defaults"
    typer.echo(f"Using {source}.")
    typer.echo(f"Ollama at {host} (embeddings)")
    if os.environ.get("OLLAMA_HOST"):
        typer.secho(
            "Note: OLLAMA_HOST is set in your shell. rai ignores it (it is for the "
            "`ollama` command); use [ollama] host in rai.toml or RAI_OLLAMA_HOST "
            "for embeddings.",
            fg="yellow",
        )
    all_ok = True
    try:
        tags = httpx.get(f"{host}/api/tags", timeout=5).json()
        names = {m["name"] for m in tags.get("models", [])}
        all_ok &= _ok(f"Ollama at {host} (embeddings)", True)
        fix = f"ollama pull {embedding_ref.model}"
        if names and embedding_ref.model not in names:
            fix += "\n     the server has: " + ", ".join(sorted(names))
            close = difflib.get_close_matches(embedding_ref.model, sorted(names), n=1)
            if close:
                fix += f"\n     closest: {close[0]}"
            fix += "\n     or fix [models] embedding in rai.toml"
        all_ok &= _ok(
            f"embedding model {embedding_ref}", embedding_ref.model in names, fix
        )
    except (httpx.HTTPError, ValueError):
        all_ok &= _ok(
            f"Ollama at {host} (embeddings)",
            False,
            "Start it, or check your port forward and [ollama] host in rai.toml",
        )
    key = opencode_go_key()
    all_ok &= _ok(
        "OpenCode Go key set",
        bool(key),
        f"Add {' or '.join(OPENCODE_GO_API_KEY_ENVS)} to {_env_hint(project)}",
    )
    if key:
        for provider in sorted({ref.provider for _, ref in chat_refs}):
            url = OPENCODE_MODELS_URLS[provider]
            try:
                resp = httpx.get(
                    url,
                    headers={"Authorization": f"Bearer {key}", "User-Agent": "rai/0.1"},
                    timeout=15,
                )
                resp.raise_for_status()
                data = resp.json()
                items = (
                    data
                    if isinstance(data, list)
                    else (data.get("data") or data.get("models") or [])
                )
                available = {m.get("id") for m in items if isinstance(m, dict)}
                for stage, ref in chat_refs:
                    if ref.provider != provider:
                        continue
                    all_ok &= _ok(
                        f"{stage} model {ref}",
                        ref.model in available,
                        "check the model ID; `opencode models` lists the "
                        "account's models",
                    )
            except (httpx.HTTPError, ValueError) as exc:
                label = (
                    "OpenCode Go model list"
                    if provider == "opencode-go"
                    else f"{provider} model list"
                )
                all_ok &= _ok(label, False, f"couldn't read {url}: {exc}")
    from .zotero import Zotero

    if project:
        drift = sync_project(project, check=True).drift
        all_ok &= _ok(
            "opencode.jsonc, agent models and git hook match the settings",
            not drift,
            f"out of date: {', '.join(drift)}; run `rai sync`",
        )
        all_ok &= _ok(
            "Zotero local API",
            Zotero(project.zotero).ping(),
            "Open Zotero; Settings > Advanced > allow other applications",
        )
        storage = project.zotero.storage_dir
        all_ok &= _ok(
            f"Zotero storage at {storage}",
            storage.exists(),
            "Set [zotero] data_dir in rai.toml",
        )
    if project:
        from .memory import ledger_problems_by_file

        broken = ledger_problems_by_file(project)
        for ledger in ("commitments.jsonl", "knowledge.jsonl"):
            lines = broken.get(ledger, [])
            all_ok &= _ok(
                f"{ledger} has no problems",
                not lines,
                "; ".join(lines[:3])
                + " (if a line is unreadable, fix it with git; rai never "
                "repairs a ledger itself)",
            )
    all_ok &= _ok("pandoc", bool(shutil.which("pandoc")), "sudo apt install pandoc")
    import sqlite3

    try:
        import sqlite_vec

        conn = sqlite3.connect(":memory:")
        conn.enable_load_extension(True)
        sqlite_vec.load(conn)
        vec_ok = True
    except Exception:  # noqa: BLE001
        vec_ok = False
    all_ok &= _ok(
        "sqlite-vec loads",
        vec_ok,
        "Use a uv-managed Python: uv python install 3.12 && uv sync",
    )
    from importlib.metadata import distributions

    cuda_pkgs = sorted(
        d.metadata["Name"]
        for d in distributions()
        if (d.metadata["Name"] or "").lower().startswith(("nvidia-", "onnxruntime-gpu"))
    )
    all_ok &= _ok(
        "no CUDA packages installed locally",
        not cuda_pkgs,
        f"found {', '.join(cuda_pkgs[:4])}...; run `uv sync` to remove them",
    )
    found, major, version = _opencode_info()
    if not found:
        all_ok &= _ok("opencode", False, OPENCODE_INSTALL)
    elif major == 2:
        all_ok &= _ok(f"opencode {version} (OpenCode 2)", True)
    else:
        all_ok &= _ok(
            f"opencode {version or '?'} is not OpenCode 2", False, OPENCODE_INSTALL
        )
    for tool, fix in (
        ("uvx", "uvx ships with uv"),
        ("git", "sudo apt install git"),
    ):
        all_ok &= _ok(tool, bool(shutil.which(tool)), fix)
    env_hint = _env_hint(project)
    for key in ("TINYFISH_API_KEY", "OPENALEX_API_KEY", "UNPAYWALL_EMAIL"):
        all_ok &= _ok(
            f"{key} set",
            bool(os.environ.get(key)),
            f"Add {key} to {env_hint}",
        )
    if not project:
        say("(Run inside a project, or pass --project, to check Zotero too.)")
    raise typer.Exit(0 if all_ok else 1)


# sync / config ---------------------------------------------------------------
@app.command()
def sync(
    check: Annotated[
        bool, typer.Option(help="Only report what is out of date")
    ] = False,
    force: Annotated[
        bool, typer.Option(help="Overwrite generated files you've edited by hand")
    ] = False,
) -> None:
    """Re-render opencode.jsonc, agent models and the git hook from the settings."""
    project = _project()
    result = sync_project(project, force=force, check=check)
    if check:
        if result.drift:
            typer.secho(
                f"out of date: {', '.join(result.drift)}; run `rai sync`",
                fg="yellow",
            )
            raise typer.Exit(1)
        say("up to date")
        return
    for rel in result.written:
        say(f"updated {rel}")
    for rel in result.conflicts:
        typer.secho(
            f"{rel} was edited by hand, so it was left alone; "
            f"the new version is in {rel}.rai-new (or use --force)",
            fg="yellow",
        )
    if result.kept:
        say(f"kept your edits to {', '.join(result.kept)}")
    if not (result.written or result.conflicts):
        say("already up to date")
    raise typer.Exit(1 if result.conflicts else 0)


@app.command(name="config")
def show_config() -> None:
    """Show every setting in force and whether rai.toml overrides it."""
    try:
        project = load_project(_state["project"])
        scope = f"project {project.name}"
    except FileNotFoundError:
        project = load_defaults()
        scope = "rai's built-in defaults (no project here)"
    except ConfigError as exc:
        typer.secho(str(exc), fg="red")
        raise typer.Exit(1) from exc
    say(f"Settings for {scope}\n")
    for section, key, value, source in describe(project):
        say(f"[{section}] {key} = {value!r}   <- {source}")
    say(f"\nEmbeddings use Ollama at {ollama_host(project)}")


# ingest ----------------------------------------------------------------------
@app.command()
def ingest(
    tag: Annotated[
        list[str] | None,
        typer.Option(
            help="Only items with this Zotero tag (repeatable). This run only."
        ),
    ] = None,
    match: Annotated[
        str | None, typer.Option(help="With several --tag: any (default) or all")
    ] = None,
    collection: Annotated[
        str | None, typer.Option(help="Use this Zotero collection for this run")
    ] = None,
    all_items: Annotated[
        bool, typer.Option("--all", help="Whole Zotero library, this run only")
    ] = False,
    local: Annotated[bool, typer.Option(help="Ingest files in sources-local/")] = False,
    dry_run: Annotated[bool, typer.Option(help="List what would be ingested")] = False,
    reembed: Annotated[
        bool, typer.Option(help="Re-embed every chunk with the configured model")
    ] = False,
    pdf_engine: Annotated[str, typer.Option(help="docling or pymupdf")] = "docling",
) -> None:
    """Index sources from Zotero (configured scope, or --tag/--collection)."""
    from .ingest import ingest_local, ingest_zotero
    from .ingest import reembed as do_reembed
    from .zotero import ZoteroError

    project = _project()
    if reembed:
        say(f"Re-embedded {do_reembed(project, say=say)} chunks.")
        return
    if match and match not in {"any", "all"}:
        typer.secho("--match must be 'any' or 'all'", fg="red")
        raise typer.Exit(1)
    try:
        if local:
            report = ingest_local(
                project, dry_run=dry_run, pdf_engine=pdf_engine, say=say
            )
        else:
            report = ingest_zotero(
                project,
                collection=collection,
                tags=tag,
                tag_match=match,
                all_items=all_items,
                dry_run=dry_run,
                pdf_engine=pdf_engine,
                say=say,
            )
    except (ValueError, ZoteroError, RuntimeError) as exc:
        typer.secho(str(exc), fg="red")
        raise typer.Exit(1) from exc
    _print_report(report, dry_run)


def _print_report(report, dry_run: bool) -> None:  # noqa: ANN001
    if dry_run:
        say(f"{len(report.planned)} item(s) in scope:")
        for line in report.planned:
            say(f"  {line}")
        return
    for label, items in (
        ("added", report.added),
        ("updated", report.updated),
        ("removed", report.removed),
    ):
        if items:
            say(f"{label}: {', '.join(items)}")
    say(f"unchanged: {len(report.unchanged)}")
    for old, new in report.renamed:
        say(f"citation key changed in Zotero: {old} -> {new} (card and note moved)")
    if report.generated_keys:
        typer.secho(
            f"{len(report.generated_keys)} item(s) have no citation key in Zotero, so "
            f"rai made temporary ones: {', '.join(report.generated_keys)}. In Zotero, "
            "select them and choose Better BibTeX > Refresh BibTeX key, then rerun; "
            "rai will follow the new keys.",
            fg="yellow",
        )
    if report.placeholder_keys:
        typer.secho(
            f"{len(report.placeholder_keys)} item(s) use placeholder citation keys: "
            f"{', '.join(report.placeholder_keys)}. In Zotero, select them and choose "
            "Better BibTeX > Refresh BibTeX key, then rerun; rai will follow the new "
            "keys.",
            fg="yellow",
        )
    for key, why in report.skipped:
        typer.secho(f"skipped {key}: {why}", fg="yellow")
    for key, status, detail in report.flagged:
        typer.secho(f"flagged {key} [{status}]: {detail}", fg="yellow")
    if report.metadata_only:
        keys = report.metadata_only[:10]
        more = ", …" if len(report.metadata_only) > len(keys) else ""
        say(
            f"{len(report.metadata_only)} held without text (no attachment in "
            f"Zotero): {', '.join(keys)}{more}"
        )


# inspect / status / check ----------------------------------------------------
@app.command()
def inspect(
    source: Annotated[str, typer.Argument(help="Cite key or source id")],
    limit: Annotated[int, typer.Option(help="Blocks to show (0 = all)")] = 60,
) -> None:
    """Print a source's extracted blocks with their locations."""
    from .store import Store, is_metadata_only, loc_label, read_unavailable_message

    project = _project()
    store = Store(project)
    row = store.source(source)
    if row is None:
        typer.secho(f"No source {source!r}.", fg="red")
        raise typer.Exit(1)
    if is_metadata_only(row):
        say(read_unavailable_message(str(row["cite_key"] or source)))
        store.close()
        return
    say(f"{row['cite_key']}: {row['title']} ({row['year']})  [{row['status']}]")
    if row["status_detail"]:
        say(f"  note: {row['status_detail']}")
    blocks = store.blocks(row["id"])
    say(f"  {len(blocks)} blocks\n")
    for b in blocks[: limit or None]:
        where = loc_label([b]) or f"seq {b['seq']}"
        text = b["text"] if len(b["text"]) < 300 else b["text"][:300] + " ..."
        say(f"[{where} | {b['kind']} | {b['heading_path'] or '-'}]\n  {text}")
    store.close()


@app.command()
def status() -> None:
    """Flagged sources, stale notes and the state of the claims ledger."""
    from .render import sync_project
    from .status import compute, embedding_problem

    project = _project()
    s = compute(project)
    if s.metadata_only:
        say(f"{s.sources} sources indexed ({s.metadata_only} held without text)")
    else:
        say(f"{s.sources} sources indexed")
    for key, st, detail in s.flagged:
        typer.secho(f"  flagged {key} [{st}]: {detail}", fg="yellow")
    if s.stale_notes:
        typer.secho("Stale notes: " + ", ".join(s.stale_notes_detail), fg="yellow")
        say("  run `rai refresh`")
    else:
        say("All notes current.")
    c = s.claims
    say(f"Claims: {c.get('total', 0)} " + str(c.get("by_status", {})))
    say(f"Unresolved objections: {s.open_objections}; decisions: {s.decisions}")
    say(
        f"Knowledge nodes: {s.active_notes} active, "
        f"{s.deleted_notes} archived/superseded"
    )
    if s.pending_tend_ops:
        typer.secho(
            f"Pending tend proposals: {s.pending_tend_ops} (run `rai tend`)",
            fg="cyan",
        )
    if s.notes_with_unverified_evidence:
        typer.secho(
            "Active knowledge nodes with unverified stored evidence: "
            + ", ".join(s.notes_with_unverified_evidence)
            + " (`rai show note K`; `rai check` re-verifies quotations)",
            fg="yellow",
        )
    if s.notes_citing_missing_sources:
        typer.secho(
            "Knowledge nodes cite sources no longer in the library: "
            + ", ".join(s.notes_citing_missing_sources)
            + " (the nodes are kept; recheck their evidence)",
            fg="yellow",
        )
    for problem in s.ledger_problems:
        typer.secho(f"LEDGER: {problem}", fg="red")
    if s.ledger_problems:
        typer.secho(
            "Some ledger problems need attention. If a line is unreadable, fix it "
            "with git (it is never repaired automatically); otherwise follow the "
            "guidance above, then run `rai status` again.",
            fg="red",
        )
    if s.note_index_problem:
        typer.secho(s.note_index_problem, fg="yellow")
    for warning in s.question_warnings:
        typer.secho(warning, fg="yellow")
    if s.foreign_memory_files:
        typer.secho(
            "Files in reports/memory/ that rai did not write (left alone; it only "
            "removes its own): " + ", ".join(s.foreign_memory_files),
            fg="yellow",
        )
    if s.unknown_citations:
        typer.secho(
            "Drafts cite keys that aren't in the index: "
            + ", ".join(s.unknown_citations)
            + " (a typo, an item outside the project's scope, or a key changed "
            "in Zotero)",
            fg="yellow",
        )
    from .usage import format_usage, usage_summary

    for line in format_usage(usage_summary(project)):
        say(line)
    from .opencode_sessions import OpenCodeUnavailable, unwrapped_sessions

    try:
        pending = unwrapped_sessions(project)
    except (OpenCodeUnavailable, OSError):
        pending = []  # OpenCode is not available: say nothing
    if pending:
        shown = ", ".join(
            f"{p.id} ({p.title or 'untitled'}, "
            f"{p.updated.date() if p.updated else '?'})"
            for p in pending
        )
        say(
            f"{len(pending)} session(s) ended without /wrap: {shown}. "
            "Recover with `rai wrap --from-session <id>`."
        )
    drift = sync_project(project, check=True).drift
    if drift:
        typer.secho(
            "Generated files out of sync with the settings: "
            + ", ".join(drift)
            + "; run `rai sync`",
            fg="yellow",
        )
    problem = embedding_problem(project)
    if problem:
        typer.secho(problem, fg="yellow")


@app.command()
def show(
    what: Annotated[
        str,
        typer.Argument(
            help="brief, corpus_map, manuscript_map, chapter_note, claims, "
            "objections, decisions, reading, sources, candidates, sessions, "
            "pairings, notes, note or pending_tend"
        ),
    ],
    target: Annotated[str, typer.Argument(help="For note: the id, e.g. K7")] = "",
    file: Annotated[str, typer.Option(help="A draft file (for chapter_note)")] = "",
    status: Annotated[
        str,
        typer.Option(
            help="For objections: open, will_address, ...; for candidates: "
            "shortlisted, maybe, read, dismissed, possible_match; for "
            "notes: active, deleted, all"
        ),
    ] = "",
    limit: Annotated[
        int,
        typer.Option(
            help="For sessions, notes or pairings: how many (sessions default 5, "
            "pairings 12)"
        ),
    ] = 0,
    source: Annotated[
        str, typer.Option(help="For notes: only those citing this cite key")
    ] = "",
    history: Annotated[
        bool, typer.Option("--history", help="For note: show its event history")
    ] = False,
    include_deleted: Annotated[
        bool,
        typer.Option("--include-deleted", help="For note: allow an archived note"),
    ] = False,
) -> None:
    """Print one of the project's internal notes. You never need to; you can."""
    from .notes import note_history_text

    project = _project()
    if what.strip().lower() == "note" and history:
        if not target.strip():
            say("note needs an id (for example N7).")
            return
        say(note_history_text(project, target))
        return
    say(
        read_notes(
            project,
            what,
            file=file,
            status=status,
            limit=limit,
            note_id=target,
            include_deleted=include_deleted,
            source=source,
        )
    )


@app.command()
def check(
    files: Annotated[
        list[Path] | None, typer.Argument(help="Note files to check")
    ] = None,
    all_notes: Annotated[
        bool,
        typer.Option("--all", help="Also check quotations in deleted working notes"),
    ] = False,
) -> None:
    """Verify every cited quotation in reports/, source cards and working notes."""
    from .check import check_quotes

    project = _project()
    results = check_quotes(
        project,
        [f.resolve() for f in files] if files else None,
        include_deleted=all_notes,
    )
    bad = 0
    for r in results:
        colour = {"exact": "green", "near": "yellow", "elsewhere": "yellow"}.get(
            r.status, "red"
        )
        bad += r.status not in {"exact"}
        typer.secho(f"{r.status:9} {r.file}  [@{r.cite_key}, {r.location}]", fg=colour)
        typer.echo(f'          "{r.quote[:90]}"')
        if r.detail:
            typer.echo(f"          {r.detail}")
    say(f"{len(results)} quotations checked, {bad} need attention.")
    raise typer.Exit(1 if any(r.status == "not_found" for r in results) else 0)


# notes -----------------------------------------------------------------------
@app.command()
def cards(
    cite_keys: Annotated[
        list[str] | None, typer.Argument(help="Specific sources")
    ] = None,
    all_sources: Annotated[
        bool, typer.Option("--all", help="Rebuild every card")
    ] = False,
    diff: Annotated[str | None, typer.Option(help="Show changes to one card")] = None,
    notes_only: Annotated[
        bool,
        typer.Option(help="Only refresh project notes (e.g. after editing questions)"),
    ] = False,
) -> None:
    """Build or refresh source cards (default: only stale ones)."""
    from .cards import (
        build_card,
        build_project_note,
        card_diff,
        has_card,
        no_card_message,
        stale_project_notes,
        stale_sources,
    )
    from .store import Store

    project = _project()
    if diff:
        say(card_diff(project, diff))
        return
    store = Store(project)
    if notes_only:
        targets = stale_project_notes(project, store)
        for source in targets:
            say(f"{source['cite_key']}: project note")
            build_project_note(project, store, source, say=say)
        say(f"{len(targets)} project note(s) refreshed.")
        store.close()
        return
    if cite_keys:
        targets = [s for k in cite_keys if (s := store.source(k)) is not None]
    elif all_sources:
        targets = store.sources()
    else:
        targets = stale_sources(project, store)
    for source in [s for s in targets if not has_card(s)]:
        say(no_card_message(str(source["cite_key"]), source))
    targets = [s for s in targets if has_card(s)]
    for n, source in enumerate(targets, start=1):
        say(f"[{n}/{len(targets)}] {source['cite_key']}")
        build_card(project, store, source, say=say)
    for source in stale_project_notes(project, store):
        build_project_note(project, store, source, say=say)
    say(f"{len(targets)} card(s) built.")
    store.close()


@app.command(name="map")
def corpus_map(
    rebuild: Annotated[bool, typer.Option(help="Rewrite every theme")] = False,
) -> None:
    """Update the corpus map from the cards."""
    from .corpus_map import build_map

    project = _project()
    try:
        build_map(project, say=say, rebuild=rebuild)
    except RuntimeError as exc:
        typer.secho(str(exc), fg="red")
        raise typer.Exit(1) from exc
    say("Wrote .rai/corpus/map.md")


@app.command()
def manuscript(
    file: Annotated[Path | None, typer.Argument(help="One draft file")] = None,
    force: Annotated[bool, typer.Option(help="Re-map even if unchanged")] = False,
) -> None:
    """Map changed draft files, extract claims, update the manuscript map."""
    from .manuscript import build_manuscript

    project = _project()
    done = build_manuscript(
        project, only=file.resolve() if file else None, force=force, say=say
    )
    say(f"{len(done)} draft file(s) mapped.")


@app.command()
def brief() -> None:
    """Regenerate the briefing every agent loads."""
    from .brief import build_brief

    build_brief(_project())
    say("Wrote .rai/brief.md")


@app.command()
def refresh(
    ingest_sources: Annotated[
        bool, typer.Option("--ingest/--no-ingest", help="Ingest first")
    ] = True,
    dry_run: Annotated[
        bool,
        typer.Option(
            "--dry-run",
            help="Show what would be rebuilt and its model calls; change nothing",
        ),
    ] = False,
) -> None:
    """Ingest, then bring every stale note up to date, then rebuild the briefing."""
    from .brief import build_brief
    from .candidates import render_reading_list, with_library_status
    from .cards import (
        build_card,
        build_project_note,
        remove_cards_without_a_card,
        stale_project_notes,
        stale_sources,
    )
    from .corpus_map import build_map
    from .ingest import ingest_local, ingest_zotero
    from .manuscript import build_manuscript
    from .memory import CommitmentsStore, sync_knowledge_index
    from .status import compute
    from .store import Store, is_metadata_only
    from .tending import TendEngine
    from .zotero import ZoteroError

    project = _project()
    if dry_run:
        from .refresh_plan import compute_refresh_plan, format_refresh_plan

        say(format_refresh_plan(compute_refresh_plan(project)))
        return
    before = {
        candidate["id"]: candidate["in_library"]
        for candidate in with_library_status(
            project, CommitmentsStore(project).candidates()
        )
        if candidate["in_library"]
    }
    if ingest_sources:
        if project.zotero.collection or project.zotero.tags:
            try:
                _print_report(ingest_zotero(project, say=say), False)
            except (ZoteroError, RuntimeError) as exc:
                typer.secho(f"Zotero ingest skipped: {exc}", fg="yellow")
        else:
            typer.secho("No Zotero scope in rai.toml; skipping Zotero.", fg="yellow")
        if any(project.sources_local_dir.iterdir()):
            _print_report(ingest_local(project, say=say), False)
    # Refresh citations.json first so project notes see the latest draft uses.
    build_manuscript(project, say=say)
    store = Store(project)
    for key in remove_cards_without_a_card(project, store):
        source = store.source(key)
        reason = (
            "held without text"
            if source is not None and is_metadata_only(source)
            else "it is your own writing now"
        )
        say(f"{key}: removed the card ({reason})")
    stale = stale_sources(project, store)
    updated_keys: list[str] = []
    for n, source in enumerate(stale, start=1):
        say(f"card [{n}/{len(stale)}] {source['cite_key']}")
        build_card(project, store, source, say=say)
        updated_keys.append(source["cite_key"])
    for source in stale_project_notes(project, store):
        say(f"project note {source['cite_key']}")
        build_project_note(project, store, source, say=say)
        if source["cite_key"] not in updated_keys:
            updated_keys.append(source["cite_key"])
    store.close()
    render_reading_list(project)
    after = {
        candidate["id"]: candidate["in_library"]
        for candidate in with_library_status(
            project, CommitmentsStore(project).candidates()
        )
        if candidate["in_library"]
    }
    new_ids = sorted(
        after.keys() - before.keys(),
        key=lambda cid: (0, int(cid[1:])) if cid[1:].isdigit() else (1, cid),
    )
    for cid in new_ids:
        say(f"{cid} is now in your library as {after[cid]}")
    if compute(project).corpus_map_stale:
        build_map(project, say=say)
    note_result = sync_knowledge_index(project)
    if note_result.get("warning"):
        typer.secho(note_result["warning"], fg="yellow")
    TendEngine(project).tend_after_refresh(updated_keys=updated_keys or None, say=say)
    build_brief(project)
    from .history_digest import run_background

    result = run_background(project)
    if result.get("skipped"):
        say(str(result["skipped"]))
    elif result["digested"]:
        say(f"Wrote {result['digested']} history digest(s).")
    say("Refresh complete.")


history_app = typer.Typer(
    help="The conversation history: sync it with OpenCode and inspect it."
)
app.add_typer(history_app, name="history")


@history_app.command("sync")
def history_sync(
    reparse: Annotated[
        str,
        typer.Option("--reparse", help="Rebuild one session from its export, e.g. S14"),
    ] = "",
) -> None:
    """Bring OpenCode's past sessions into the history, or rebuild one."""
    from .history import ingest_sessions, reparse_session
    from .opencode_sessions import OpenCodeUnavailable

    project = _project()
    if reparse:
        try:
            turns = reparse_session(project, reparse)
        except KeyError:
            typer.secho(
                f"No session {reparse!r}. Run `rai history sync` first.", fg="red"
            )
            raise typer.Exit(1) from None
        except (OpenCodeUnavailable, OSError) as exc:
            typer.secho(str(exc), fg="red")
            raise typer.Exit(1) from exc
        say(f"Rebuilt {reparse.strip().upper()}: {turns} turns.")
        return
    report = ingest_sessions(project)
    if report.unavailable:
        typer.secho(report.unavailable, fg="yellow")
    if report.new_sessions or report.new_turns:
        say(
            f"Added {report.new_sessions} session(s) and "
            f"{report.new_turns} turn(s) to the history."
        )
    elif not report.unavailable and not report.mismatched:
        say("History is up to date.")
    for handle in report.mismatched:
        typer.secho(
            f"{handle} changed since it was stored. "
            f"Run `rai history sync --reparse {handle}`.",
            fg="yellow",
        )


@history_app.command("digest")
def history_digest(
    max_digests: Annotated[
        int, typer.Option("--max", help="At most this many digests (default 20)")
    ] = 20,
    dry_run: Annotated[
        bool,
        typer.Option("--dry-run", help="List sessions needing a digest; make no calls"),
    ] = False,
) -> None:
    """Write the digests that are missing or out of date."""
    from .history_digest import digest_candidates, run_background

    project = _project()
    if dry_run:
        candidates = digest_candidates(project)
        for candidate in candidates:
            say(
                f"{candidate['session']}  {candidate['chars']} characters  "
                f"{candidate['turns']} turns"
            )
        say(f"{len(candidates)} session(s) need a digest.")
        return
    result = run_background(project, max_digests=max_digests)
    if result.get("skipped"):
        say(str(result["skipped"]))
        return
    say(f"Wrote {result['digested']} digest(s).")
    for failure in result["failed"]:
        typer.secho(str(failure), fg="yellow")


@history_app.command("forget")
def history_forget(
    session: Annotated[str, typer.Argument(help="Session handle, e.g. S14")],
    turns: Annotated[
        str, typer.Option("--turns", help="Turns to forget, e.g. 3-7; omit for all")
    ] = "",
    reason: Annotated[str, typer.Option("--reason", help="Why it is forgotten")] = "",
) -> None:
    """Remove text from rai's history and search."""
    from .history import forget_session

    project = _project()
    try:
        numbers = None
        if turns.strip():
            start, end = _turn_range(turns)
            numbers = list(range(start, end + 1))
        result = forget_session(project, session, numbers, reason)
    except KeyError:
        typer.secho(f"No session {session!r}. Run `rai history sync` first.", fg="red")
        raise typer.Exit(1) from None
    except (OSError, ValueError) as exc:
        typer.secho(str(exc), fg="red")
        raise typer.Exit(1) from exc
    if result.get("warning"):
        typer.secho(str(result["warning"]), fg="yellow")
    say(
        "Removed from rai's history and search. It is still in your project's git "
        "history (until you rewrite it) and in OpenCode's own storage; delete the "
        "session in OpenCode too if you want it gone there."
    )


def _turn_range(text: str) -> tuple[int, int]:
    if not text.strip():
        return 0, 0
    match = re.fullmatch(r"\s*(\d+)\s*(?:-\s*(\d+))?\s*", text)
    if not match:
        raise ValueError("--turns must be N or N-M, for example 30-40.")
    start = int(match.group(1))
    end = int(match.group(2) or start)
    if end < start:
        raise ValueError("--turns must not end before it starts.")
    return start, end


@history_app.command("list")
def history_list() -> None:
    """List earlier sessions, newest first."""
    from .history_index import list_sessions

    project = _project()
    result = list_sessions(project)
    if result.get("warning"):
        typer.secho(str(result["warning"]), fg="yellow")
    if not result["sessions"]:
        say("No sessions in the history yet.")
        return
    for item in result["sessions"]:
        agents = ", ".join(item["agents"]) or "no named agent"
        say(
            f"{item['session']}  {item['first_date']}..{item['last_date']}  "
            f"{agents}  {item['turns']} turns  [{item['digest']}] {item['title']}"
        )
        if item["summary"]:
            say(f"  {item['summary']}")
    say(f"{result['total']} session(s).")


@history_app.command("show")
def history_show(
    session: Annotated[str, typer.Argument(help="Session handle, e.g. S14")],
    turns: Annotated[str, typer.Option("--turns", help="Turn range, e.g. 30-40")] = "",
) -> None:
    """Show one session's digest or turns."""
    from .history_index import read_history

    project = _project()
    try:
        start, end = _turn_range(turns)
    except ValueError as exc:
        typer.secho(str(exc), fg="red")
        raise typer.Exit(1) from None
    result = read_history(project, session, start, end)
    if result.get("error"):
        typer.secho(str(result["error"]), fg="red")
        raise typer.Exit(1)
    if result.get("warning"):
        typer.secho(str(result["warning"]), fg="yellow")
    if digest := result.get("digest"):
        say(str(digest.get("title") or ""))
        if digest.get("summary"):
            say(str(digest["summary"]))
    if not result["turns"]:
        say("No turns in that range.")
    for turn in result["turns"]:
        say(f"{turn['ref']} · {turn['date']} · {turn['speaker']}")
        say(f"  {turn['text']}")


@history_app.command("search")
def history_search(
    query: Annotated[str, typer.Argument(help="Words or phrase to find")],
    exact: Annotated[
        bool, typer.Option("--exact", help="Match the exact phrase")
    ] = False,
    speaker: Annotated[str, typer.Option(help="writer, peer, critic or tool")] = "",
) -> None:
    """Search earlier conversations."""
    from .history_index import search_history

    project = _project()
    result = search_history(
        project,
        query,
        mode="exact" if exact else "hybrid",
        speaker=speaker,
    )
    for warning in result["warnings"]:
        typer.secho(str(warning), fg="yellow")
    if not result["hits"]:
        say("No matching turns.")
    for hit in result["hits"]:
        say(f"{hit['ref']}  {hit['date']}  {hit['speaker']}")
        say(f"  {hit['text']}")
        if hit["later_matches"]:
            say("  later: " + ", ".join(hit["later_matches"]))
    for digest in result["sessions"]:
        say(
            f"{digest['session']} ({digest['date']}): {digest['title']} — "
            f"{digest['summary']}"
        )


note_app = typer.Typer(help="Add, edit or archive your own working notes.")
app.add_typer(note_app, name="note")

NOTE_TEMPLATE = (
    "---\n"
    "title: {title}\n"
    "kind: {kind}   # concept_note | tension | source_bridge | thread\n"
    "sources: {sources}\n"
    "abstract: {abstract}\n"
    "{links}"
    "---\n"
    "{body}\n"
)


def _edit_text(text: str) -> str:
    """Open text in $EDITOR and return what was saved."""
    import shlex
    import subprocess
    import tempfile

    editor = os.environ.get("EDITOR") or os.environ.get("VISUAL") or "vi"
    with tempfile.NamedTemporaryFile(
        "w+", suffix=".md", delete=False, encoding="utf-8"
    ) as fh:
        fh.write(text)
        path = fh.name
    try:
        subprocess.run([*shlex.split(editor), path], check=True)
        return Path(path).read_text(encoding="utf-8")
    finally:
        Path(path).unlink(missing_ok=True)


def _parse_note(text: str) -> tuple[dict[str, Any], str]:
    import yaml

    match = re.match(r"^---\n(.*?)\n---\n?(.*)$", text, re.DOTALL)
    if not match:
        raise typer.BadParameter("The note needs the --- front matter block.")
    return (yaml.safe_load(match.group(1)) or {}), match.group(2).strip()


def _after_note_change(project: Project) -> None:
    from .brief import build_brief
    from .memory import sync_knowledge_index

    sync_knowledge_index(project)
    build_brief(project)


@note_app.command("add")
def note_add() -> None:
    """Write a note of your own. It is kept as yours, in your words."""
    from .memory import KnowledgeStore

    project = _project()
    text = _edit_text(
        NOTE_TEMPLATE.format(
            title="", kind="concept_note", sources="[]", abstract="", links="", body=""
        )
    )
    meta, body = _parse_note(text)
    title, abstract = (
        str(meta.get("title") or "").strip(),
        str(meta.get("abstract") or "").strip(),
    )
    if not title or not abstract:
        typer.secho("A note needs a title and an abstract; nothing saved.", fg="red")
        raise typer.Exit(1)
    result = KnowledgeStore(project).create_node(
        title=title,
        abstract=abstract,
        body=body,
        kind=str(meta.get("kind") or "concept_note"),
        sources=list(meta.get("sources") or []),
        links=meta.get("links") or None,
        author="writer",
        recorded_by="cli",
        writer_utterance=body or abstract,
        confirmed_by_writer=True,
    )
    if not result.get("ok"):
        typer.secho(str(result.get("error")), fg="red")
        raise typer.Exit(1)
    _after_note_change(project)
    say(f"Saved {result['id']}.")
    for warning in result.get("warnings") or []:
        typer.secho(warning, fg="yellow")


@note_app.command("edit")
def note_edit(note_id: str) -> None:
    """Edit a note in your editor; you are asked whether it becomes yours."""
    import yaml

    from .memory import KnowledgeStore

    project = _project()
    ks = KnowledgeStore(project)
    node = ks.node(note_id)
    if node is None:
        typer.secho(f"No note {note_id!r}.", fg="red")
        raise typer.Exit(1)
    links = (
        "links: " + yaml.safe_dump(node.links, default_flow_style=True).strip() + "\n"
        if node.links
        else ""
    )
    before = NOTE_TEMPLATE.format(
        title=node.title,
        kind=node.kind.value,
        sources=yaml.safe_dump(node.sources, default_flow_style=True).strip(),
        abstract=node.abstract,
        links=links,
        body=node.body,
    )
    after = _edit_text(before)
    if after.strip() == before.strip():
        say("No changes.")
        return
    meta, body = _parse_note(after)
    # Editing a note is not claiming it. Only say it is yours if it is.
    mine = node.author == "writer" and node.confirmed_by_writer
    if not mine:
        mine = typer.confirm(
            "Make this note yours (your idea, not the agent's)?", default=False
        )
    result = ks.revise_node(
        node.id,
        kind=str(meta.get("kind") or node.kind.value),
        title=str(meta.get("title") or "").strip() or None,
        abstract=str(meta.get("abstract") or "").strip() or None,
        body=body,
        sources=list(meta.get("sources") or []),
        links=meta.get("links") or None,
        # If it stays an agent's note, the edit is the writer's endorsement.
        author="writer" if mine else node.author,
        recorded_by="cli",
        writer_utterance=body if body != node.body else "",
        confirmed_by_writer=True,
    )
    if not result.get("ok"):
        typer.secho(str(result.get("error")), fg="red")
        raise typer.Exit(1)
    _after_note_change(project)
    say(f"Updated {node.id}.")
    for warning in result.get("warnings") or []:
        typer.secho(warning, fg="yellow")


@note_app.command("archive")
def note_archive(
    note_id: str,
    note: Annotated[str, typer.Option("--note", help="Why it is archived")] = "",
) -> None:
    """Archive a note: it leaves search and the briefing but stays in history."""
    from .memory import KnowledgeStore

    project = _project()
    result = KnowledgeStore(project).archive_node(note_id, note)
    if not result.get("ok"):
        typer.secho(str(result.get("error")), fg="red")
        raise typer.Exit(1)
    _after_note_change(project)
    say(f"Archived {result['id']}.")


def _link_sessions(project: Project) -> None:
    """Link wrapped episodes to their OpenCode sessions. Quiet when OpenCode is
    not available: this is a convenience, never a requirement."""
    from .opencode_sessions import OpenCodeUnavailable, link_unrecorded_episodes

    try:
        link_unrecorded_episodes(project)
    except (OpenCodeUnavailable, OSError):
        pass


@app.command()
def wrap(
    from_file: Annotated[
        Path | None,
        typer.Option(
            "--from-file",
            help="A transcript: JSON or JSON lines of {role, text} turns, or the "
            "output of `opencode session export <id>`",
        ),
    ] = None,
    from_session: Annotated[
        str | None,
        typer.Option(
            "--from-session",
            help="An OpenCode session id, or `latest` (the most recent session "
            "that did not run /wrap)",
        ),
    ] = None,
    session: Annotated[str, typer.Option("--session", help="The session id")] = "",
    force: Annotated[
        bool,
        typer.Option("--force", help="Recover a session even if it ran /wrap"),
    ] = False,
) -> None:
    """Recover a session that ended without /wrap, from its transcript.

    Records a summary episode (labelled as written by a model, not by you) and
    queues any apparent commitments as questions for you, quoting your own
    words. It never records a decision.
    """
    from .brief import build_brief
    from .opencode_sessions import (
        OpenCodeUnavailable,
        called_wrap,
        export_session,
        export_turns,
        project_sessions,
        recorded_sessions,
    )
    from .wrap_recover import (
        exported_session_id,
        load_transcript,
        recover_session,
    )

    project = _project()
    if (from_file is None) == (from_session is None):
        typer.secho("Give exactly one of --from-file and --from-session.", fg="red")
        raise typer.Exit(1)

    def refuse_if_recorded(session_id: str) -> None:
        from .memory import KnowledgeStore

        for ep in KnowledgeStore(project).episodes(include_superseded=True):
            if session_id and ep["session"] == session_id:
                typer.secho(
                    f"Session {session_id} is already recorded as {ep['id']}.", fg="red"
                )
                raise typer.Exit(1)

    if from_session is not None:
        _link_sessions(project)
        try:
            if from_session == "latest":
                from datetime import UTC, datetime, timedelta

                from .opencode_sessions import verdict

                done = recorded_sessions(project)
                quiet_since = datetime.now(UTC) - timedelta(minutes=10)
                told = False
                found = None
                for s in project_sessions(project):
                    if s.id in done:
                        continue
                    if s.updated is not None and s.updated > quiet_since:
                        # It may still be open elsewhere, and a /wrap there would
                        # then record a second episode for it.
                        if not told:
                            say(
                                f"Skipping {s.id}: it was active in the last 10 "
                                "minutes and may still be open. Name it explicitly "
                                "to recover it."
                            )
                            told = True
                        continue
                    try:
                        data = export_session(project, s.id)
                    except OpenCodeUnavailable:
                        continue  # one session that will not export is not the end
                    # Only a session that did not run /wrap and was not slight.
                    if verdict(data) == (False, True):
                        found = (s.id, data, export_turns(data))
                        break
                if found is None:
                    typer.secho(
                        "No session without /wrap to recover (every recent session "
                        "ran it, is slight, is still active, or is already recorded).",
                        fg="red",
                    )
                    raise typer.Exit(1)
                session, data, turns = found
            else:
                session = from_session
                refuse_if_recorded(session)
                data = export_session(project, session)
                turns = export_turns(data)
                if called_wrap(data) and not force:
                    typer.secho(
                        "This session ran /wrap; nothing to recover (--force to "
                        "recover it anyway).",
                        fg="red",
                    )
                    raise typer.Exit(1)
        except OpenCodeUnavailable as exc:
            typer.secho(str(exc), fg="red")
            typer.secho(
                "Use --from-file with `opencode session export <id> > file.json`.",
                fg="red",
            )
            raise typer.Exit(1) from exc
    else:
        assert from_file is not None
        turns = load_transcript(from_file)
        # An export names its own session.
        session = session or exported_session_id(from_file)
        refuse_if_recorded(session)

    if not turns:
        typer.secho("No turns found in that session.", fg="red")
        raise typer.Exit(1)
    result = recover_session(project, turns, session=session)
    if not result.get("ok"):
        typer.secho(str(result.get("error")), fg="red")
        raise typer.Exit(1)
    build_brief(project)
    say(f"Recorded {result['id']} from {len(turns)} turns.")
    if result["questions"]:
        say(f"{result['questions']} question(s) wait for you (`rai tend`).")


@app.command()
def refs(
    key: Annotated[str, typer.Argument(help="A library source's cite key")],
) -> None:
    """What a library source cites, and who in the library cites it.

    Read from the footnotes and bibliographies already ingested, so it works for
    books OpenAlex knows little about.
    """
    from .references import format_graph, local_graph

    graph = local_graph(_project(), key)
    if graph is None:
        typer.secho(f"No source {key!r} in the library.", fg="red")
        raise typer.Exit(1)
    say(format_graph(graph))


@app.command()
def audit() -> None:
    """List every record labelled as the writer's own, and who really wrote it.

    Exits non-zero if any record carries the writer's label without the writer
    as its author.
    """
    from .audit import audit as run_audit
    from .audit import format_audit

    report = run_audit(_project())
    say(format_audit(report))
    if not report.ok:
        raise typer.Exit(1)


@app.command()
def tend(
    approve_all: Annotated[
        bool, typer.Option("--approve-all", help="Approve all pending proposals")
    ] = False,
    dismiss: Annotated[
        bool, typer.Option("--dismiss", help="Discard the pending tend plan")
    ] = False,
    approve: Annotated[
        list[str] | None,
        typer.Option("--approve", help="Approve specific op id(s), e.g. T1"),
    ] = None,
    skip: Annotated[
        list[str] | None,
        typer.Option("--skip", help="Skip specific op id(s), e.g. T2"),
    ] = None,
    yes: Annotated[
        bool,
        typer.Option(
            "--yes", "-y", help="With --approve-all: do not ask for confirmation"
        ),
    ] = False,
    rollup_episodes: Annotated[
        bool,
        typer.Option(
            "--rollup-episodes",
            help="Fold old session summaries into one episode per month (no model)",
        ),
    ] = False,
    older_than: Annotated[
        int,
        typer.Option("--older-than", help="With --rollup-episodes: age in days"),
    ] = 45,
) -> None:
    """Inspect, approve, or dismiss staged memory-tending proposals."""
    from .tending import (
        apply_tend_plan,
        dismiss_tend_plan,
        format_tend_plan,
        pending_tend_plan,
    )

    project = _project()
    if yes and not approve_all:
        typer.secho("--yes has no effect without --approve-all.", fg="yellow")
    if rollup_episodes:
        from .brief import build_brief
        from .memory import KnowledgeStore, sync_knowledge_index

        rolled = KnowledgeStore(project).rollup_episodes(older_than)
        if not rolled:
            say(f"No month has two or more sessions older than {older_than} days.")
            return
        for item in rolled:
            if item.get("ok"):
                say(
                    f"Rolled up {len(item['superseded'])} entries in "
                    f"{item['month']} into {item['id']}."
                )
            else:
                typer.secho(f"{item['month']}: {item.get('error')}", fg="red")
        sync_knowledge_index(project)
        build_brief(project)
        return
    if dismiss:
        res = dismiss_tend_plan(project)
        say(f"Dismissed {res['dismissed']} tending proposal(s).")
        return
    plan = pending_tend_plan(project)
    if plan is None:
        say("No pending tending proposals.")
        return
    if approve_all:
        # A bulk approval changes memory in ways the writer has not looked at
        # one by one, so show everything and ask first.
        say(format_tend_plan(plan, verbose=True, project=project))
        count = sum(
            1
            for op in plan.operations
            if op.status == "pending" and op.action != "ask_writer"
        )
        if not yes and not typer.confirm(f"\nApply all {count} operation(s)?"):
            say("Nothing applied.")
            return
    if approve_all or approve or skip:
        decisions = {}
        for oid in approve or []:
            decisions[oid.strip().upper()] = {"action": "approve"}
        for oid in skip or []:
            decisions[oid.strip().upper()] = {"action": "skip"}
        res = apply_tend_plan(project, decisions=decisions, approve_all=approve_all)
        say(
            f"Applied {res['applied']}, skipped {res['skipped']}, "
            f"answered {res['answered']}, {res['remaining']} remaining."
        )
        for err in res["errors"]:
            typer.secho(err, fg="red")
        return
    say(format_tend_plan(plan, verbose=True, project=project))
    say("\nRun `rai tend --approve-all`, `--approve T1`, `--skip T2`, or `--dismiss`.")


@app.command()
def selftest(
    slow: Annotated[
        bool, typer.Option(help="Include the slow tests (real pipeline, long context)")
    ] = False,
    agents: Annotated[
        bool, typer.Option(help="Include OpenCode agent runs (drafts guard, etc.)")
    ] = False,
    only: Annotated[
        str | None,
        typer.Option(
            help="Only tests matching this pytest -k expression, e.g. embedding"
        ),
    ] = None,
) -> None:
    """Test your real setup: OpenCode Go models, Ollama embeddings, Zotero,
    Docling, APIs, MCP servers and OpenCode.

    Pass --project (before the command) to also check that project's Zotero
    scope, references.bib and a real PDF.
    """
    import importlib.util
    import sys

    if importlib.util.find_spec("pytest") is None:
        typer.secho("pytest isn't installed; run `uv sync` (with dev deps).", fg="red")
        raise typer.Exit(1)
    args = [
        sys.executable,
        "-m",
        "pytest",
        str(HARNESS_ROOT / "tests" / "live"),
        "--live",
        "-ra",
        "-p",
        "no:cacheprovider",
    ]
    if slow:
        args.append("--slow")
    if agents:
        args.append("--agents")
    if only:
        args += ["-k", only]
    try:
        project = load_project(_state["project"])
        args += ["--live-project", str(project.root)]
        say(f"Checking project {project.root}")
    except FileNotFoundError:
        say("No project given: checking the setup with a scratch project only.")
    raise typer.Exit(subprocess.call(args, cwd=HARNESS_ROOT))


@app.command(name="open")
def open_session() -> None:
    """Start OpenCode in the project."""
    project = _project()
    found, major, version = _opencode_info()
    if not found or major != 2:
        what = "isn't on PATH" if not found else f"is version {version or '?'}"
        typer.secho(f"`opencode` {what}.", fg="red")
        typer.secho(OPENCODE_INSTALL.replace("\n     ", "\n  "), fg="red")
        raise typer.Exit(1)
    binary = shutil.which("opencode")
    from .brief import build_brief, since_last_session
    from .history import ingest_sessions
    from .history_digest import spawn_background

    report = ingest_sessions(project, limit=5)
    if report.unavailable:
        typer.secho(report.unavailable, fg="yellow")
    if report.new_sessions:
        say(f"Added {report.new_sessions} session(s) to the history.")
    for handle in report.mismatched:
        typer.secho(
            f"{handle} changed since it was stored. "
            f"Run `rai history sync --reparse {handle}`.",
            fg="yellow",
        )
    # Always rebuild: the briefing is what the session starts from, and it can
    # be stale after edits, a refresh or a tending run since it was written.
    build_brief(project)
    for line in since_last_session(project):
        say(line)
    from .opencode_sessions import OpenCodeUnavailable, cached_unwrapped

    _link_sessions(project)
    try:
        waiting = len(cached_unwrapped(project))  # the cache only: no exports
    except (OpenCodeUnavailable, OSError):
        waiting = 0
    if waiting:
        say(f"{waiting} earlier session(s) ended without /wrap; see `rai status`.")
    try:
        spawn_background(project)
    except OSError as exc:
        logging.getLogger("rai.cli").warning(
            "Could not start the history digest: %s", exc
        )
    os.chdir(project.root)
    # OpenCode takes its working directory from $PWD, which chdir doesn't update;
    # without this it would open in whatever folder you ran `rai open` from.
    os.environ["PWD"] = str(project.root)
    os.execv(binary, [binary])


@app.command()
def serve() -> None:
    """Run the MCP server (OpenCode starts this; you don't need to)."""
    from .server import serve as run

    try:
        run(_state["project"])
    except (FileNotFoundError, ConfigError) as exc:
        typer.secho(str(exc), fg="red", err=True)  # OpenCode shows stderr
        raise typer.Exit(1) from exc


if __name__ == "__main__":
    app()
