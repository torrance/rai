"""The `rai` command line. Run `rai --help` or `rai <command> --help`."""

from __future__ import annotations

import logging
import os
import re
import shutil
import subprocess
from functools import wraps
from pathlib import Path
from typing import Annotated, Any

import typer

from .config import (
    CHAT_STAGES,
    EMBED_STAGE,
    HARNESS_ROOT,
    TEMPLATE_DIR,
    ConfigError,
    ModelRef,
    Project,
    describe,
    env_hint,
    load_defaults,
    load_project,
    ollama_host,
    parse_agent_ref,
    parse_ref,
)
from .history import IngestReport
from .history_digest import DEFAULT_MAX_DIGESTS
from .logs import setup_logging
from .notes import read_notes
from .progress import (
    Output,
)
from .progress import (
    step as progress_step,
)
from .providers import Provider, ProviderError, provider_for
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


def _say_ingest(report: IngestReport) -> None:
    if report.unavailable:
        typer.secho(report.unavailable, fg="yellow")
    for handle in report.mismatched:
        typer.secho(
            f"{handle} changed since it was stored. "
            f"Run `rai history sync --reparse {handle}`.",
            fg="yellow",
        )


def _project() -> Project:
    try:
        project = load_project(_state["project"])
    except (FileNotFoundError, ConfigError) as exc:
        typer.secho(str(exc), fg="red")
        raise typer.Exit(1) from exc
    project.ensure_dirs()
    setup_logging(project, "rai.log")
    return project


say = Output(typer.echo)


def with_progress(fn):
    """Run a pipeline command with a quiet-period progress heartbeat."""

    @wraps(fn)
    def wrapped(*args, **kwargs):
        with say.progress():
            return fn(*args, **kwargs)

    return wrapped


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
    stage_refs = [
        (
            stage,
            parse_ref(getattr(settings.models, stage), field=f"[models] {stage}"),
        )
        for stage in (*CHAT_STAGES, EMBED_STAGE)
    ]
    source = "this project's rai.toml" if project else "rai's built-in defaults"
    typer.echo(f"Using {source}.")
    if any(ref.provider == "ollama" for _, ref in stage_refs):
        typer.echo(f"Ollama at {host}")
    if os.environ.get("OLLAMA_HOST"):
        typer.secho(
            "Note: OLLAMA_HOST is set in your shell. rai ignores it (it is for the "
            "`ollama` command); use [ollama] host in rai.toml or RAI_OLLAMA_HOST "
            "for Ollama.",
            fg="yellow",
        )
    all_ok = True
    by_provider: dict[str, tuple[Provider, list[tuple[str, ModelRef]]]] = {}
    for stage, ref in stage_refs:
        try:
            provider = provider_for(ref, field=f"[models] {stage}")
        except ProviderError as exc:
            all_ok &= _ok(f"[models] {stage}", False, str(exc))
            continue
        by_provider.setdefault(provider.name, (provider, []))[1].append((stage, ref))
    for name in sorted(by_provider):
        provider, stages = by_provider[name]
        if provider.key_envs:
            try:
                key = provider.api_key(project)
            except ProviderError:
                key = ""
            all_ok &= _ok(
                f"{provider.label} key set",
                bool(key),
                f"Add {' or '.join(provider.key_envs)} to {env_hint(project)}",
            )
            if not key:
                continue  # the model list cannot be read; the line above says why
        try:
            available = provider.list_models(settings)
        except ProviderError as exc:
            all_ok &= _ok(
                f"{provider.label} model list", False, provider.unreachable_hint(exc)
            )
            continue
        for stage, ref in stages:
            all_ok &= _ok(
                f"{stage} model {ref}",
                ref.model in available,
                provider.missing_model_hint(stage, ref, available),
            )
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
        for ledger in ("commitments.jsonl",):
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
    try:
        import torch

        hip = getattr(torch.version, "hip", None)
        cuda = torch.version.cuda
        backend = f"ROCm {hip}" if hip else f"CUDA {cuda}" if cuda else "CPU"
        all_ok &= _ok(f"PyTorch {backend} build", True)
        if hip or cuda:
            all_ok &= _ok(
                "PyTorch can see a GPU",
                torch.cuda.is_available(),
                "check the GPU driver, or install the CPU dependency group",
            )
    except Exception as exc:  # noqa: BLE001 - a broken torch install must not crash doctor
        all_ok &= _ok("PyTorch loads", False, f"{exc}; run `uv sync`")
    docling_device = os.environ.get("DOCLING_DEVICE", "").strip()
    if docling_device:
        try:
            from docling.datamodel.accelerator_options import AcceleratorOptions
            from docling.utils.accelerator_utils import decide_device

            options = AcceleratorOptions()
            selected = decide_device(options.device)
            all_ok &= _ok(f"Docling device {docling_device} -> {selected}", True)
        except Exception as exc:  # noqa: BLE001 - report bad device settings clearly
            all_ok &= _ok(
                f"Docling device {docling_device}",
                False,
                f"{str(exc).rstrip('. ')}; fix DOCLING_DEVICE or install "
                "the matching backend",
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
    if found and major == 2:
        if project:
            from .opencode_sessions import OpenCodeUnavailable, available_models

            try:
                available = available_models(project)
            except OpenCodeUnavailable as exc:
                typer.secho(
                    f"Note: could not check the Peer and Critic models: {exc}",
                    fg="yellow",
                )
            else:
                for agent in ("peer", "critic"):
                    ref = parse_agent_ref(
                        getattr(project.agents, agent), field=f"[agents] {agent}"
                    )
                    all_ok &= _ok(
                        f"{agent} model {ref}",
                        ref.base in available,
                        "connect that provider in OpenCode, or fix "
                        f"[agents] {agent} in rai.toml (`opencode models` lists them)",
                    )
        else:
            say("(Run inside a project to check the Peer and Critic models.)")
    for tool, fix in (
        ("uvx", "uvx ships with uv"),
        ("git", "sudo apt install git"),
    ):
        all_ok &= _ok(tool, bool(shutil.which(tool)), fix)
    hint = env_hint(project)
    for key in ("TINYFISH_API_KEY", "OPENALEX_API_KEY", "UNPAYWALL_EMAIL"):
        all_ok &= _ok(
            f"{key} set",
            bool(os.environ.get(key)),
            f"Add {key} to {hint}",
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
    for rel in result.removed:
        say(f"removed {rel}")
    for rel in result.conflicts:
        typer.secho(
            f"{rel} was edited by hand, so it was left alone; "
            f"the new version is in {rel}.rai-new (or use --force)",
            fg="yellow",
        )
    if result.kept:
        say(f"kept your edits to {', '.join(result.kept)}")
    if result.retired_kept:
        typer.secho(
            "Retired but edited by you, so left in place: "
            + ", ".join(result.retired_kept),
            fg="yellow",
        )
    changed = result.written or result.removed or result.conflicts
    if not (changed or result.retired_kept):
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
    embed_ref = parse_ref(project.models.embedding, field="[models] embedding")
    embed_provider = provider_for(embed_ref, field="[models] embedding")
    say(f"\nEmbeddings use {embed_provider.label} ({project.models.embedding})")


# ingest ----------------------------------------------------------------------
@app.command()
@with_progress
def reembed() -> None:
    """Recompute all vectors after changing the embedding model or its dimensions."""
    from .reembed import reembed as do_reembed

    project = _project()
    try:
        result = do_reembed(project, say=say)
    except Exception as exc:  # noqa: BLE001 - report the command's failure
        typer.secho(str(exc), fg="red")
        raise typer.Exit(1) from exc
    for warning in result.get("warnings") or []:
        typer.secho(str(warning), fg="yellow")
    if result.get("warnings"):
        raise typer.Exit(1)


@app.command()
@with_progress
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
    pdf_engine: Annotated[str, typer.Option(help="docling or pymupdf")] = "docling",
) -> None:
    """Index sources from Zotero (configured scope, or --tag/--collection)."""
    from .ingest import ingest_local, ingest_zotero
    from .zotero import ZoteroError

    project = _project()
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
    say(
        f"  Ingest summary: {len(report.added)} added, "
        f"{len(report.updated)} updated, {len(report.removed)} removed, "
        f"{len(report.unchanged)} unchanged, {len(report.skipped)} skipped."
    )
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
    for problem in report.annotation_problems:
        typer.secho(f"annotation warning: {problem}", fg="yellow")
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
    try:
        row = store.source(source)
        if row is None:
            typer.secho(f"No source {source!r}.", fg="red")
            raise typer.Exit(1)
        if is_metadata_only(row):
            say(read_unavailable_message(str(row["cite_key"] or source)))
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
    finally:
        store.close()


@app.command()
def status() -> None:
    """Flagged sources, stale summaries and record counts."""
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
    if s.stale_summaries:
        typer.secho(
            "Stale card, note or map summaries: " + ", ".join(s.stale_summary_detail),
            fg="yellow",
        )
        say(
            "  run `rai refresh` for changed content; "
            "`rai refresh --all-stale` also rebuilds model-only stale summaries"
        )
    else:
        say("Card, note and map summaries: current.")
    say(f"Unresolved objections: {s.open_objections}; decisions: {s.decisions}")
    from .history import ingest_sessions
    from .history_digest import digest_candidates
    from .history_index import history_index_state, history_sessions

    report = ingest_sessions(project)
    _say_ingest(report)
    sessions, history_warnings = history_sessions(project)
    for warning in history_warnings:
        typer.secho(warning, fg="yellow")
    turn_count = sum(row["turn_count"] for row in sessions)
    candidates = digest_candidates(project)
    waiting = len(candidates)
    model_only = sum(1 for c in candidates if c.get("model_stale"))
    if model_only:
        say(
            f"History: {len(sessions)} sessions, {turn_count} turns; "
            f"{waiting - model_only} waiting for a digest, {model_only} deferred "
            "(stale only because the model changed; "
            f"`rai refresh --all-stale` writes them, at most "
            f"{DEFAULT_MAX_DIGESTS} per run)."
        )
    else:
        say(
            f"History: {len(sessions)} sessions, {turn_count} turns; "
            f"{waiting} waiting for a digest."
        )
    state = history_index_state(project)
    if state["mismatch"]:
        typer.secho(
            "History: meaning-based search is off until `rai reembed`.",
            fg="yellow",
        )
    if state["missing"]:
        typer.secho(
            "History search index is missing vectors for "
            f"{state['missing']} turn part(s); run `rai refresh`.",
            fg="yellow",
        )
    for warning in s.question_warnings:
        typer.secho(warning, fg="yellow")
    for problem in s.ledger_problems:
        typer.secho(f"LEDGER: {problem}", fg="red")
    if s.ledger_problems:
        typer.secho(
            "Some ledger problems need attention. If a line is unreadable, fix it "
            "with git (it is never repaired automatically); otherwise follow the "
            "guidance above, then run `rai status` again.",
            fg="red",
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
            help="brief, corpus_map, draft_index, objections, decisions, "
            "reading, sources, candidates or annotations; corpus_map is a "
            "model's reading, not the writer's own words or map"
        ),
    ],
    file: Annotated[str, typer.Option(help="A draft file (for draft_index)")] = "",
    status: Annotated[
        str,
        typer.Option(
            help="For objections: open, will_address, ...; for candidates: "
            "shortlisted, maybe, read, dismissed, possible_match"
        ),
    ] = "",
    limit: Annotated[
        int,
        typer.Option(
            help="For sources, candidates, annotations or sessions: "
            "how many (sessions default 5)"
        ),
    ] = 0,
    source: Annotated[
        str, typer.Option(help="For annotations: only this cite key")
    ] = "",
    candidate: Annotated[
        str, typer.Option(help="For candidates: one C id, e.g. C9")
    ] = "",
) -> None:
    """Print one of the project's internal records. You never need to; you can."""
    project = _project()
    say(
        read_notes(
            project,
            what,
            file=file,
            status=status,
            limit=limit,
            source=source,
            candidate=candidate,
        )
    )


@app.command()
def check(
    files: Annotated[
        list[Path] | None, typer.Argument(help="Report files to check")
    ] = None,
) -> None:
    """Verify every cited quotation in reports/ and source cards."""
    from .check import check_quotes

    project = _project()
    results = check_quotes(project, [f.resolve() for f in files] if files else None)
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
    raise typer.Exit(
        1 if any(r.status in {"not_found", "cannot check"} for r in results) else 0
    )


# notes -----------------------------------------------------------------------
@app.command()
@with_progress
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
    """Build or refresh source cards (default: only changed stale ones)."""
    from .cards import (
        CARD_MODEL_CHANGED_REASON,
        PROJECT_NOTE_MODEL_CHANGED_REASON,
        build_cards,
        build_project_notes,
        card_diff,
        card_json_path,
        has_card,
        no_card_message,
        partition_model_only,
        stale_card_details,
        stale_project_note_details,
        unique_sources,
    )
    from .store import Store

    project = _project()
    if diff:
        say(card_diff(project, diff))
        return
    store = Store(project)
    try:
        requested: list[Any] = []
        if cite_keys:
            resolved = [(k, store.source(k)) for k in cite_keys]
            missing = list(dict.fromkeys(k for k, s in resolved if s is None))
            if missing:
                typer.secho(f"Unknown source(s): {', '.join(missing)}", fg="red")
                raise typer.Exit(1)
            requested = unique_sources(s for _, s in resolved if s is not None)
        deferred_notes = 0
        if notes_only:
            if cite_keys:
                targets = []
                for source in requested:
                    if not has_card(source):
                        say(no_card_message(str(source["cite_key"]), source))
                    elif not card_json_path(project, source["cite_key"]).exists():
                        say(
                            f"No card built yet for {source['cite_key']}; "
                            f"run `rai cards {source['cite_key']}` first."
                        )
                    else:
                        targets.append(source)
            elif all_sources:
                targets = [
                    s
                    for s in store.sources()
                    if has_card(s) and card_json_path(project, s["cite_key"]).exists()
                ]
            else:
                rebuild, deferred = partition_model_only(
                    stale_project_note_details(project, store),
                    PROJECT_NOTE_MODEL_CHANGED_REASON,
                )
                targets = [s for s, _ in rebuild]
                deferred_notes = len(deferred)
            if targets:
                build_project_notes(project, store, targets, say=say)
            say(f"{len(targets)} project note(s) refreshed.")
            if deferred_notes:
                typer.secho(
                    f"{deferred_notes} project note(s) deferred (stale only because "
                    "the model changed); run `rai cards --notes-only --all` to "
                    "rebuild them.",
                    fg="yellow",
                )
            return
        deferred_cards = 0
        if cite_keys:
            targets = requested
        elif all_sources:
            targets = store.sources()
        else:
            rebuild, deferred = partition_model_only(
                stale_card_details(project, store), CARD_MODEL_CHANGED_REASON
            )
            targets = [s for s, _ in rebuild]
            deferred_cards = len(deferred)
        for source in [s for s in targets if not has_card(s)]:
            say(no_card_message(str(source["cite_key"]), source))
        targets = unique_sources(s for s in targets if has_card(s))
        if targets:
            build_cards(project, store, targets, say=say)
            build_project_notes(project, store, targets, say=say)
        if not cite_keys:
            note_details = stale_project_note_details(project, store)
            if not all_sources:
                note_details, deferred = partition_model_only(
                    note_details, PROJECT_NOTE_MODEL_CHANGED_REASON
                )
                deferred_notes = len(deferred)
            if note_details:
                build_project_notes(
                    project, store, [source for source, _ in note_details], say=say
                )
        say(f"{len(targets)} card(s) built.")
        if deferred_cards or deferred_notes:
            parts = []
            if deferred_cards:
                parts.append(f"{deferred_cards} card(s)")
            if deferred_notes:
                parts.append(f"{deferred_notes} project note(s)")
            remedy = (
                "rai cards --all" if deferred_cards else "rai cards --notes-only --all"
            )
            typer.secho(
                f"Deferred (stale only because the model changed): {', '.join(parts)}; "
                f"run `{remedy}` to rebuild them.",
                fg="yellow",
            )
    finally:
        store.close()


@app.command(name="map")
@with_progress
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
@with_progress
def manuscript(
    file: Annotated[Path | None, typer.Argument(help="One draft file")] = None,
) -> None:
    """Update the deterministic draft section index and citations.json."""
    from .manuscript import DRAFT_SUFFIXES, build_manuscript

    project = _project()
    only: Path | None = None
    if file is not None:
        raw = file
        if not file.is_absolute() and (project.root / file).exists():
            raw = project.root / file
        target = raw.resolve()
        if (
            not target.is_relative_to(project.drafts_dir.resolve())
            or target.suffix.lower() not in DRAFT_SUFFIXES
            or not target.is_file()
        ):
            typer.secho(
                f"{file} is not a draft file under {project.drafts_dir_name}/.",
                fg="red",
            )
            raise typer.Exit(1)
        only = target
    done = build_manuscript(
        project,
        only=only,
        say=say,
    )
    say(f"{len(done)} draft file(s) indexed.")


@app.command()
def brief(
    freeze: Annotated[
        bool,
        typer.Option(
            "--freeze",
            help="Also copy the rebuilt briefing to .rai/brief-frozen.md for OpenCode",
        ),
    ] = False,
) -> None:
    """Regenerate the live briefing (and optionally the frozen session snapshot)."""
    from .brief import build_brief

    project = _project()
    seeded = not project.brief_frozen_path.exists()
    build_brief(project, freeze=freeze)
    if freeze:
        say("Wrote .rai/brief.md and .rai/brief-frozen.md")
    elif seeded:
        say("Wrote .rai/brief.md and seeded .rai/brief-frozen.md")
    else:
        say("Wrote .rai/brief.md")


@app.command()
@with_progress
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
    all_stale: Annotated[
        bool,
        typer.Option(
            "--all-stale",
            help="Rebuild everything stale, including artefacts stale only "
            "because the model changed",
        ),
    ] = False,
) -> None:
    """Ingest, rebuild changed content, then rebuild the briefing.

    Artefacts stale only because the model changed are deferred unless
    --all-stale is given.
    """
    from .brief import build_brief
    from .candidates import render_reading_list, with_library_status
    from .cards import (
        CARD_MODEL_CHANGED_REASON,
        PROJECT_NOTE_MODEL_CHANGED_REASON,
        build_cards,
        build_project_notes,
        partition_model_only,
        remove_cards_without_a_card,
        stale_card_details,
        stale_project_note_details,
    )
    from .corpus_map import (
        CORPUS_MAP_MODEL_CHANGED_REASON,
        build_map,
        map_hashes,
    )
    from .ingest import ingest_local, ingest_zotero
    from .manuscript import build_manuscript
    from .memory import CommitmentsStore
    from .status import compute
    from .store import Store, is_metadata_only
    from .zotero import ZoteroError

    defer = not all_stale
    project = _project()
    if dry_run:
        from .history_digest import digest_candidates
        from .refresh_plan import compute_refresh_plan, format_refresh_plan

        plan = compute_refresh_plan(project, changed_only=defer)
        candidates = digest_candidates(project)
        plan.digest_waiting = len(candidates)
        plan.digest_deferred = (
            0 if all_stale else sum(1 for c in candidates if c.get("model_stale"))
        )
        say(format_refresh_plan(plan, changed_only=defer))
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
    card_details = stale_card_details(project, store)
    deferred_cards = 0
    if defer:
        card_details, deferred = partition_model_only(
            card_details, CARD_MODEL_CHANGED_REASON
        )
        deferred_cards = len(deferred)
    stale = [source for source, _ in card_details]
    if stale:
        build_cards(project, store, stale, say=say)
        build_project_notes(project, store, stale, say=say)
    note_details = stale_project_note_details(project, store)
    deferred_notes = 0
    if defer:
        note_details, deferred = partition_model_only(
            note_details, PROJECT_NOTE_MODEL_CHANGED_REASON
        )
        deferred_notes = len(deferred)
    built_notes = [source for source, _ in note_details]
    if built_notes:
        build_project_notes(project, store, built_notes, say=say)
    corpus_inputs_present = bool(map_hashes(project, store))
    store.close()
    say.section("Rendering the reading list...")
    render_reading_list(project)
    progress_step(say, 1, 1, "reading list updated")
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
    say.status("checking library state")
    snapshot = compute(project)
    corpus_deferred = False
    # Defer the corpus map only when its sole reason is the summarising
    # model change and no cards/notes were rebuilt in this pass; rebuilt
    # inputs build it even when post-pass reasons are empty, and an
    # absent map (with card inputs) reports "no corpus map yet".
    rebuilt_inputs = bool(stale or built_notes)
    if snapshot.corpus_map_stale or (rebuilt_inputs and corpus_inputs_present):
        if (
            defer
            and not rebuilt_inputs
            and snapshot.stale_reasons.get("corpus map")
            == [CORPUS_MAP_MODEL_CHANGED_REASON]
        ):
            corpus_deferred = True
        else:
            build_map(project, say=say)
    from .history_digest import run_background

    result = run_background(project, defer_model_only=defer, say=say)
    if result.get("skipped"):
        say(str(result["skipped"]))
        say.section("Rebuilding the briefing...")
        build_brief(project)
        progress_step(say, 1, 1, "briefing rebuilt")
    elif result["digested"]:
        say(f"Wrote {result['digested']} history digest(s).")
    deferred_digests = 0 if result.get("skipped") else result.get("deferred", 0)
    deferred_parts = []
    if deferred_cards:
        deferred_parts.append(f"{deferred_cards} card(s)")
    if deferred_notes:
        deferred_parts.append(f"{deferred_notes} project note(s)")
    if deferred_digests:
        deferred_parts.append(
            f"{deferred_digests} digests "
            f"(at most {DEFAULT_MAX_DIGESTS} written per run)"
        )
    if corpus_deferred:
        deferred_parts.append("the corpus map")
    if deferred_parts:
        typer.secho(
            "Deferred (stale only because the model changed): "
            + ", ".join(deferred_parts)
            + ". Run `rai refresh --all-stale` to rebuild them.",
            fg="yellow",
        )
    say("Refresh complete.")


history_app = typer.Typer(
    help="The conversation history: sync it with OpenCode and inspect it."
)
app.add_typer(history_app, name="history")


def _warn_stale_tool_sessions(project) -> bool:
    from .history import stale_tool_sessions

    stale = stale_tool_sessions(project)
    if stale:
        typer.secho(
            f"{len(stale)} session(s) have old tool records; run "
            f"`rai history sync --reparse SESSION` for each: {', '.join(stale)}",
            fg="yellow",
        )
    return bool(stale)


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
        _warn_stale_tool_sessions(project)
        return
    report = ingest_sessions(project)
    _say_ingest(report)
    stale = _warn_stale_tool_sessions(project)
    if report.new_sessions or report.new_turns:
        say(
            f"Added {report.new_sessions} session(s) and "
            f"{report.new_turns} turn(s) to the history."
        )
    elif not report.unavailable and not report.mismatched and not stale:
        say("History is up to date.")


@history_app.command("digest")
@with_progress
def history_digest(
    max_digests: Annotated[
        int,
        typer.Option(
            "--max", help=f"At most this many digests (default {DEFAULT_MAX_DIGESTS})"
        ),
    ] = DEFAULT_MAX_DIGESTS,
    quiet_minutes: Annotated[
        int | None,
        typer.Option(
            "--quiet-minutes",
            help="Only digest sessions quiet for this many minutes (default: 15)",
        ),
    ] = None,
    dry_run: Annotated[
        bool,
        typer.Option("--dry-run", help="List sessions needing a digest; make no calls"),
    ] = False,
    all_stale: Annotated[
        bool,
        typer.Option(
            "--all-stale",
            help="Also rewrite digests stale only because the model changed",
        ),
    ] = False,
) -> None:
    """Write the digests that are missing or out of date."""
    from datetime import timedelta

    from .history_digest import QUIET, digest_candidates, run_background

    project = _project()
    quiet = QUIET if quiet_minutes is None else timedelta(minutes=max(0, quiet_minutes))
    cap = max(0, max_digests)

    def _is_deferred(candidate: dict) -> bool:
        return not all_stale and bool(candidate.get("model_stale"))

    if dry_run:
        candidates = digest_candidates(project, quiet=quiet)
        deferred = [c for c in candidates if _is_deferred(c)]
        shown = [c for c in candidates if not _is_deferred(c)]
        for candidate in shown:
            say(
                f"{candidate['session']}  {candidate['chars']} characters  "
                f"{candidate['turns']} turns"
            )
        say(f"{len(shown)} session(s) need a digest (at most {cap} written).")
        if deferred:
            say(
                f"{len(deferred)} session(s) deferred (stale only because the "
                f"model changed; at most {cap} written per run). Run "
                "`rai history digest --all-stale` to rewrite them."
            )
        return
    result = run_background(
        project,
        max_digests=max_digests,
        quiet=quiet,
        defer_model_only=not all_stale,
        say=say,
    )
    if result.get("skipped"):
        say(str(result["skipped"]))
        return
    say(f"Wrote {result['digested']} digest(s).")
    if result.get("deferred"):
        typer.secho(
            f"{result['deferred']} digest(s) deferred (stale only because the "
            f"model changed; at most {cap} written per run). Run "
            "`rai history digest --all-stale` to rewrite them.",
            fg="yellow",
        )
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
    tool_output: Annotated[
        bool,
        typer.Option(
            "--tool-output", help="Show stored tool arguments, result and error"
        ),
    ] = False,
) -> None:
    """Show one session's digest or turns."""
    from .history_index import read_history

    project = _project()
    try:
        start, end = _turn_range(turns)
    except ValueError as exc:
        typer.secho(str(exc), fg="red")
        raise typer.Exit(1) from None
    result = read_history(project, session, start, end, include_tool_output=tool_output)
    if result.get("error"):
        typer.secho(str(result["error"]), fg="red")
        raise typer.Exit(1)
    if result.get("warning"):
        typer.secho(str(result["warning"]), fg="yellow")
    if digest := result.get("digest"):
        say(str(digest.get("title") or ""))
        if digest.get("summary"):
            say(str(digest["summary"]))
    elif note := result.get("digest_note"):
        typer.secho(str(note), fg="yellow")
    if not result["turns"]:
        say("No turns in that range.")
    for turn in result["turns"]:
        say(f"{turn['ref']} · {turn['date']} · {turn['speaker']}")
        say(f"  {turn['text']}")
        tool = turn.get("tool")
        if tool and tool_output:
            caller = tool.get("called_by") or "unknown"
            status = tool.get("status") or "unknown"
            say(f"  tool: {tool.get('name', '')} by {caller} [{status}]")
            for key in ("args_chars", "result_chars", "error_chars"):
                if key in tool:
                    say(f"  {key}: {tool[key]}")
            if tool.get("args_clipped"):
                say("  arguments clipped")
            if tool.get("result_clipped"):
                say("  result clipped")
            if tool.get("error_clipped"):
                say("  error clipped")
            if tool.get("truncated_by_opencode"):
                say("  OpenCode truncated this result")
            for key in ("args", "result", "error"):
                value = tool.get(key)
                if value:
                    say(f"  {key}: {value}")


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
    """Test your real setup: configured models and embeddings, Zotero,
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
    _say_ingest(report)
    if report.new_sessions:
        say(f"Added {report.new_sessions} session(s) to the history.")
    # Always rebuild and freeze before spawning the background digest: OpenCode
    # loads .rai/brief-frozen.md so later live rebuilds keep prompt caching warm.
    build_brief(project, freeze=True)
    for line in since_last_session(project):
        say(line)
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
