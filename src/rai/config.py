"""Project configuration.

Built-in defaults live in this module. Every project folder holds its own
``rai.toml``; keys absent there use the built-in default. Secrets stay in a
project's ``.env`` file or the user-level rai env file, not in ``rai.toml``.
"""

from __future__ import annotations

import os
import tomllib
from collections.abc import Iterator
from dataclasses import dataclass, field, fields
from pathlib import Path

HARNESS_ROOT = Path(__file__).resolve().parents[2]
PACKAGE_DIR = Path(__file__).resolve().parent
TEMPLATE_DIR = PACKAGE_DIR / "templates" / "project"
PROMPT_DIR = PACKAGE_DIR / "prompts"

# Bump this to make every generated artefact stale at once; editing a prompt makes
# only the artefacts built from it stale (see llm.ARTEFACT_PROMPTS).
PROMPT_VERSION = "5"

# Rai's own model slots. Each is a single model reference; there is no fallback.
CHAT_STAGES = ("reading", "summarising")
EMBED_STAGE = "embedding"

DEFAULT_READING_MODEL = "opencode-go/deepseek-v4.1-flash"
DEFAULT_SUMMARISING_MODEL = "opencode-go/deepseek-v4.1-flash"
DEFAULT_PEER_MODEL = "opencode-go/deepseek-v4.1-flash"
DEFAULT_CRITIC_MODEL = "opencode-go/gemini-4-argon"
DEFAULT_EMBED_MODEL = "ollama/qwen3-embedding:8b-q4_K_M"
DEFAULT_EMBED_DIMS = 4096


class ConfigError(ValueError):
    """A problem in a project's rai.toml or an environment override."""


MODEL_CACHE = HARNESS_ROOT / ".cache" / "huggingface"


def global_env_file() -> Path:
    """The user-level rai env file, under the XDG config directory."""
    configured = os.environ.get("XDG_CONFIG_HOME", "").strip()
    config_home = Path(configured) if configured else Path.home() / ".config"
    if not config_home.is_absolute():
        config_home = Path.home() / ".config"
    return config_home / "rai" / "env"


def _parse_env_file(path: Path) -> Iterator[tuple[str, str]]:
    if not path.is_file():
        return
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip().removeprefix("export ").strip()
        value = value.strip().strip('"').strip("'")
        if key and value:
            yield key, value


def load_env(project_root: Path | None = None) -> None:
    """Load KEY=VALUE lines without overriding the environment.

    Search precedence (highest first):
      1. Values already present in the process environment (for example, the shell).
      2. ``<project>/.env`` when a project is given.
      3. ``$XDG_CONFIG_HOME/rai/env`` (default: ``~/.config/rai/env``).
    Lines may use ``export KEY=value``, as in a shell profile. Repeated calls do
    not override values set by earlier calls.

    Also keeps Docling's model downloads inside the harness folder.
    """
    os.environ.setdefault("HF_HOME", str(MODEL_CACHE))
    root = project_root.resolve() if project_root is not None else None
    files = ([root / ".env"] if project_root is not None else []) + [global_env_file()]
    for path in files:
        for key, value in _parse_env_file(path):
            os.environ.setdefault(key, value)


def estimate_tokens(text: str) -> int:
    """Cheap token estimate (about four characters per token for English)."""
    return max(1, len(text) // 4)


@dataclass
class ZoteroSettings:
    api: str = "http://127.0.0.1:23119/api"
    data_dir: str = "~/Zotero"
    collection: str = ""
    tags: list[str] = field(default_factory=list)
    tag_match: str = "any"
    # Read the writer's highlights, margin comments and child notes from Zotero.
    annotations: bool = True

    @property
    def storage_dir(self) -> Path:
        return Path(self.data_dir).expanduser() / "storage"


@dataclass
class OllamaSettings:
    host: str = "http://127.0.0.1:11434"


@dataclass(frozen=True)
class ModelRef:
    """``provider/model[#variant]``; a bare name means Ollama."""

    provider: str
    model: str
    variant: str = ""

    @property
    def base(self) -> str:
        return f"{self.provider}/{self.model}"

    def __str__(self) -> str:
        return self.base + (f"#{self.variant}" if self.variant else "")


def parse_ref(
    value: str, *, field: str = "model", require_provider: bool = False
) -> ModelRef:
    """Parse ``provider/model[#variant]``.

    A bare name means Ollama for rai's own model slots. OpenCode agent
    references must name their provider explicitly, but may use any provider
    OpenCode knows.
    """
    value = (value or "").strip()
    if not value:
        raise ConfigError(f"{field} can't be empty")
    base, hash_sep, variant = value.partition("#")
    variant = variant.strip()
    if hash_sep and not variant:
        raise ConfigError(f"{field} has an empty #variant: {value!r}")
    if "#" in variant:
        raise ConfigError(f"{field} has more than one #variant: {value!r}")
    provider, sep, model = base.partition("/")
    provider = provider.strip()
    if not sep:
        if require_provider:
            raise ConfigError(
                f"{field} must be provider/model, for example "
                f"opencode-go/deepseek-v4.1-flash: {value!r}"
            )
        provider, model = "ollama", base.strip()
    model = model.strip()
    if not provider:
        raise ConfigError(f"{field} needs a provider before the slash: {value!r}")
    if not model:
        raise ConfigError(f"{field} needs a model after the provider: {value!r}")
    return ModelRef(provider=provider, model=model, variant=variant)


def parse_agent_ref(value: str, *, field: str = "agent model") -> ModelRef:
    """Parse an OpenCode agent model; any provider OpenCode knows is allowed."""
    return parse_ref(value, field=field, require_provider=True)


def model_identity(value: str) -> str:
    """Canonical provider/model form, ignoring a pipeline-ignored variant."""
    return parse_ref(value).base


def same_model(left: str | None, right: str | None) -> bool:
    """Whether two stored/configured names mean the same underlying model
    (``ollama/x`` and a bare ``x`` do; a ``#variant`` is ignored)."""
    if not left or not right:
        return False
    try:
        return model_identity(left) == model_identity(right)
    except ConfigError:
        return left == right


@dataclass
class ModelSettings:
    # One model per stage. These are all required; rai never falls back from
    # one stage to another.
    reading: str = DEFAULT_READING_MODEL
    summarising: str = DEFAULT_SUMMARISING_MODEL
    embedding: str = DEFAULT_EMBED_MODEL
    embedding_dims: int = DEFAULT_EMBED_DIMS
    query_instruction: str = (
        "Given a question about a body of texts, retrieve passages that answer it"
    )
    query_template: str = "Instruct: {instruction}\nQuery: {query}"
    document_template: str = "{text}"


@dataclass
class AgentSettings:
    # The OpenCode models behind the two chat agents. Any provider/model that
    # OpenCode can reach is allowed, with an optional #variant.
    peer: str = DEFAULT_PEER_MODEL
    critic: str = DEFAULT_CRITIC_MODEL


@dataclass
class OpenCodeSettings:
    # The command that starts rai for OpenCode's MCP server and the git hook.
    # OpenCode's chat models use its built-in provider and credential.
    rai_command: list[str] = field(default_factory=list)


# The sources paper-search-mcp can search (its own list, plus two that need paid keys).
KNOWN_PAPER_SOURCES = (
    "arxiv", "pubmed", "biorxiv", "medrxiv", "google_scholar", "iacr", "semantic",
    "crossref", "openalex", "pmc", "core", "europepmc", "dblp", "openaire",
    "citeseerx", "doaj", "base", "zenodo", "hal", "ssrn", "unpaywall", "ieee", "acm",
)  # fmt: skip


@dataclass
class ScoutSettings:
    paper_sources: list[str] = field(
        default_factory=lambda: ["openalex", "crossref", "doaj", "core", "ssrn"]
    )


@dataclass
class Limits:
    chunk_min_tokens: int = 300
    chunk_max_tokens: int = 800
    unit_min_tokens: int = 5000
    unit_max_tokens: int = 40000
    single_unit_tokens: int = 60000
    # How many unit reads may run at once in card builds and deep reads. Each
    # finished card read is checked and cached as it completes; the combined card
    # is still assembled in unit order.
    unit_read_workers: int = 4
    candidate_max_tokens: int = 60000
    search_results: int = 8
    corpus_single_pass_cards: int = 40
    # A broad deep_read reads at most this many of a book's chapters (units), and
    # no more than this many tokens of them in total. A unit can be as long as
    # unit_max_tokens, so the total must be several times that for more than one
    # unit to fit; the units are read concurrently.
    deep_read_max_units: int = 3
    deep_read_max_tokens: int = 100000


@dataclass
class Project:
    root: Path
    name: str = ""
    title: str = ""
    drafts_dir_name: str = "drafts"
    zotero: ZoteroSettings = field(default_factory=ZoteroSettings)
    models: ModelSettings = field(default_factory=ModelSettings)
    agents: AgentSettings = field(default_factory=AgentSettings)
    limits: Limits = field(default_factory=Limits)
    ollama: OllamaSettings = field(default_factory=OllamaSettings)
    opencode: OpenCodeSettings = field(default_factory=OpenCodeSettings)
    scout: ScoutSettings = field(default_factory=ScoutSettings)
    toml_data: dict = field(default_factory=dict, repr=False)

    # Paths -----------------------------------------------------------------
    @property
    def state_dir(self) -> Path:
        return self.root / ".rai"

    @property
    def db_path(self) -> Path:
        return self.state_dir / "library.db"

    @property
    def cards_dir(self) -> Path:
        return self.state_dir / "cards"

    @property
    def candidates_dir(self) -> Path:
        return self.state_dir / "candidates"

    @property
    def logs_dir(self) -> Path:
        return self.state_dir / "logs"

    @property
    def ledger_dir(self) -> Path:
        return self.state_dir / "ledger"

    @property
    def commitments_path(self) -> Path:
        return self.ledger_dir / "commitments.jsonl"

    @property
    def sources_notes_dir(self) -> Path:
        return self.state_dir / "sources"

    @property
    def corpus_dir(self) -> Path:
        return self.state_dir / "corpus"

    @property
    def manuscript_dir(self) -> Path:
        return self.state_dir / "manuscript"

    @property
    def brief_path(self) -> Path:
        return self.state_dir / "brief.md"

    @property
    def claims_path(self) -> Path:
        return self.state_dir / "claims.md"

    @property
    def reports_dir(self) -> Path:
        return self.root / "reports"

    @property
    def drafts_dir(self) -> Path:
        return self.root / self.drafts_dir_name

    @property
    def sources_local_dir(self) -> Path:
        return self.root / "sources-local"

    @property
    def project_md(self) -> Path:
        return self.root / "project.md"

    @property
    def project_text(self) -> str:
        return (
            self.project_md.read_text(encoding="utf-8")
            if self.project_md.exists()
            else ""
        )

    @property
    def reading_list(self) -> Path:
        return self.reports_dir / "reading-list.md"

    def ensure_dirs(self) -> None:
        for d in (
            self.state_dir,
            self.cards_dir,
            self.candidates_dir,
            self.logs_dir,
            self.ledger_dir,
            self.sources_notes_dir,
            self.corpus_dir,
            self.manuscript_dir,
            self.drafts_dir,
            self.sources_local_dir,
            self.reports_dir / "plans",
            self.reports_dir / "research",
            self.reports_dir / "feedback",
        ):
            d.mkdir(parents=True, exist_ok=True)

    def rel(self, path: Path) -> str:
        try:
            return str(path.resolve().relative_to(self.root.resolve()))
        except ValueError:
            return str(path)


BUILTIN = "built-in default"


def default_project(root: Path) -> Project:
    """A project using rai's built-in defaults.

    Tests replace this function to inject their own model names without
    creating a configuration file.
    """
    return Project(root=root)


def _sections(project: Project) -> dict[str, object]:
    return {
        "zotero": project.zotero,
        "models": project.models,
        "agents": project.agents,
        "limits": project.limits,
        "ollama": project.ollama,
        "opencode": project.opencode,
        "scout": project.scout,
    }


def _read_toml(path: Path) -> dict:
    try:
        return tomllib.loads(path.read_text(encoding="utf-8"))
    except tomllib.TOMLDecodeError as exc:
        raise ConfigError(f"{path}: {exc}") from exc


def _same_type(current: object, value: object) -> bool:
    if isinstance(current, bool):
        return isinstance(value, bool)
    if isinstance(current, int):
        return isinstance(value, int) and not isinstance(value, bool)
    if isinstance(current, list):
        return isinstance(value, list) and all(isinstance(v, str) for v in value)
    return isinstance(value, type(current))


def _apply(obj: object, values: dict, section: str, label: str) -> None:
    valid = {f.name for f in fields(obj)}
    for key, value in values.items():
        if key not in valid:
            raise ConfigError(
                f"{label}: unknown setting [{section}] {key}. "
                f"Valid settings: {', '.join(sorted(valid))}."
            )
        current = getattr(obj, key)
        if not _same_type(current, value):
            raise ConfigError(
                f"{label}: [{section}] {key} should be a "
                f"{type(current).__name__}, not {value!r}."
            )
        setattr(obj, key, value)


def _apply_toml(project: Project, data: dict, label: str) -> None:
    sections = _sections(project)
    for section, values in data.items():
        if section == "project":
            for key in values:
                if key not in {"name", "title"}:
                    raise ConfigError(f"{label}: unknown setting [project] {key}.")
            project.name = values.get("name", project.name)
            project.title = values.get("title", project.title)
        elif section == "drafts":
            for key in values:
                if key != "dir":
                    raise ConfigError(f"{label}: unknown setting [drafts] {key}.")
            project.drafts_dir_name = values.get("dir", project.drafts_dir_name)
        elif section in sections:
            _apply(sections[section], values, section, label)
        else:
            raise ConfigError(
                f"{label}: unknown section [{section}]. Valid sections: "
                f"project, drafts, {', '.join(sections)}."
            )


def _build(root: Path, data: dict | None = None) -> Project:
    project = default_project(root)
    if data:
        project.toml_data = data
        _apply_toml(project, data, "rai.toml")
    return project


def _validate(project: Project) -> None:
    # Imported here because providers imports this module for Project, ModelRef
    # and the environment helpers.
    from . import providers

    m = project.models
    problems = []
    if "{query}" not in m.query_template:
        problems.append("[models] query_template must contain {query}")
    if "{text}" not in m.document_template:
        problems.append("[models] document_template must contain {text}")
    if m.embedding_dims <= 0:
        problems.append("[models] embedding_dims must be positive")
    if project.limits.unit_read_workers < 1:
        problems.append("[limits] unit_read_workers must be at least 1")
    if project.limits.deep_read_max_units < 1:
        problems.append("[limits] deep_read_max_units must be at least 1")
    for stage in CHAT_STAGES:
        try:
            ref = parse_ref(getattr(m, stage), field=f"[models] {stage}")
        except ConfigError as exc:
            problems.append(str(exc))
            continue
        try:
            provider = providers.provider_for(ref, field=f"[models] {stage}")
        except providers.ProviderError as exc:
            problems.append(str(exc))
            continue
        if not provider.supports_chat:
            problems.append(
                f"[models] {stage} must use a chat provider; "
                f"{provider.label} is not one."
            )
        if ref.variant:
            problems.append(
                f"[models] {stage} can't have a #variant; variants apply only to "
                "[agents] models."
            )
    try:
        embed_ref = parse_ref(m.embedding, field="[models] embedding")
    except ConfigError as exc:
        problems.append(str(exc))
    else:
        if embed_ref.provider not in providers.EMBEDDING_PROVIDERS:
            problems.append(
                "[models] embedding must use ollama; rai does not yet use the "
                "other providers for embeddings."
            )
        else:
            try:
                provider = providers.provider_for(embed_ref, field="[models] embedding")
            except providers.ProviderError as exc:
                problems.append(str(exc))
            else:
                if not provider.supports_embed:
                    problems.append(
                        f"[models] embedding: {provider.label} cannot produce "
                        "embeddings in rai."
                    )
        if embed_ref.variant:
            problems.append("[models] embedding can't have a #variant.")
    for agent in ("peer", "critic"):
        try:
            parse_agent_ref(getattr(project.agents, agent), field=f"[agents] {agent}")
        except ConfigError as exc:
            problems.append(str(exc))
    if not project.ollama.host.strip():
        problems.append("[ollama] host can't be empty")
    sources = project.scout.paper_sources
    unknown = [x for x in sources if x not in KNOWN_PAPER_SOURCES]
    if not sources:
        problems.append("[scout] paper_sources can't be empty")
    if unknown:
        problems.append(
            f"[scout] paper_sources has unknown sources {unknown}; "
            f"known: {', '.join(KNOWN_PAPER_SOURCES)}"
        )
    if project.zotero.tag_match not in {"any", "all"}:
        problems.append("[zotero] tag_match must be 'any' or 'all'")
    if problems:
        raise ConfigError(
            "; ".join(problems) + ". `rai config` shows what is in force."
        )


def load_defaults(*, load_env_file: bool = True) -> Project:
    """Built-in defaults; optionally load the user-level env.

    Used outside a project.
    """
    if load_env_file:
        load_env()
    project = _build(HARNESS_ROOT)
    _validate(project)
    return project


def find_project_root(start: Path | None = None) -> Path:
    """Walk up from ``start`` (default: cwd) to the folder holding rai.toml."""
    here = (start or Path.cwd()).resolve()
    for candidate in (here, *here.parents):
        if (candidate / "rai.toml").exists():
            return candidate
    raise FileNotFoundError(
        f"No rai.toml found in {here} or its parents. "
        "Run this inside a project, pass --project, or create one with `rai new`."
    )


def load_project(path: Path | None = None) -> Project:
    root = find_project_root(path)
    load_env(root)
    project = _build(root, _read_toml(root / "rai.toml"))
    project.name = project.name or root.name
    _validate(project)
    return project


def normalise_host(value: str) -> str:
    """Accept '127.0.0.1:11435', 'http://host:11435/' or '.../v1'."""
    value = value.strip().rstrip("/")
    if "://" not in value:
        value = "http://" + value
    if value.endswith("/v1"):
        value = value[:-3]
    return value.rstrip("/")


def ollama_host(project: Project) -> str:
    """Where rai reaches Ollama.

    RAI_OLLAMA_HOST overrides the configured host.
    """
    if os.environ.get("RAI_OLLAMA_HOST"):
        return normalise_host(os.environ["RAI_OLLAMA_HOST"])
    return normalise_host(project.ollama.host)


def describe(project: Project) -> list[tuple[str, str, object, str]]:
    """Every setting in force, and whether rai.toml set it."""
    data = project.toml_data
    rows: list[tuple[str, str, object, str]] = []
    project_data = data.get("project", {})
    for key in ("name", "title"):
        source = "rai.toml" if key in project_data else BUILTIN
        if key == "name" and source == BUILTIN and project.name == project.root.name:
            source = "folder name"
        rows.append(("project", key, getattr(project, key), source))
    for section, obj in _sections(project).items():
        for f in fields(obj):
            source = "rai.toml" if f.name in data.get(section, {}) else BUILTIN
            value = getattr(obj, f.name)
            if section == "ollama" and f.name == "host":
                if os.environ.get("RAI_OLLAMA_HOST"):
                    source = "env RAI_OLLAMA_HOST"
                value = ollama_host(project)
            rows.append((section, f.name, value, source))
    source = "rai.toml" if "dir" in data.get("drafts", {}) else BUILTIN
    rows.append(("drafts", "dir", project.drafts_dir_name, source))
    return rows
