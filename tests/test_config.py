"""Settings: layering, validation, the Ollama address, and what they render."""

import dataclasses
import tomllib

import numpy as np
import pytest
from typer.testing import CliRunner

from rai import config as cfg
from rai import jsonc
from rai.cli import app
from rai.config import (
    ConfigError,
    Project,
    describe,
    load_harness_settings,
    load_project,
    normalise_host,
    ollama_host,
    opencode_base_url,
    parse_ref,
)
from rai.embed import embed_query, embed_texts
from rai.store import Store

runner = CliRunner()


def cli(project, *args):
    return runner.invoke(app, ["--project", str(project.root), *args])


def add_to_rai_toml(project, text):
    path = project.root / "rai.toml"
    path.write_text(path.read_text() + "\n" + text + "\n")


# The shipped file -----------------------------------------------------------
def test_shipped_config_is_complete_and_equals_the_builtin_defaults():
    """config.toml is fully populated with the defaults.

    If this fails after you edited config.toml, move the change to
    config.local.toml (gitignored) and restore config.toml.
    """
    data = tomllib.loads((cfg.HARNESS_ROOT / "config.toml").read_text())
    builtin = Project(root=cfg.HARNESS_ROOT)
    for section in ("ollama", "models", "opencode", "scout"):
        assert data[section] == dataclasses.asdict(getattr(builtin, section)), section


def test_shipped_config_loads_without_complaint(monkeypatch):
    monkeypatch.setattr("rai.config.CONFIG_FILE", cfg.HARNESS_ROOT / "config.toml")
    settings = load_harness_settings()
    assert settings.models.reading == cfg.DEFAULT_READING_MODEL
    assert settings.models.summarising == cfg.DEFAULT_SUMMARISING_MODEL
    assert settings.models.research == cfg.DEFAULT_RESEARCH_MODEL
    assert settings.models.sparring == cfg.DEFAULT_SPARRING_MODEL
    assert settings.models.embedding == cfg.DEFAULT_EMBED_MODEL
    assert settings.models.embedding_dims == cfg.DEFAULT_EMBED_DIMS
    assert settings.ollama.host == "http://127.0.0.1:11434"


# Layers ---------------------------------------------------------------------
def test_layers_override_in_order_and_report_their_source(tmp_path, monkeypatch):
    harness = tmp_path / "config.toml"
    local = tmp_path / "config.local.toml"
    harness.write_text(
        '[models]\nreading = "ollama/from-harness"\nembedding = "ollama/e1"\n'
    )
    local.write_text('[models]\nreading = "ollama/from-local"\n')
    monkeypatch.setattr("rai.config.CONFIG_FILE", harness)
    monkeypatch.setattr("rai.config.LOCAL_CONFIG_FILE", local)
    root = tmp_path / "p"
    root.mkdir()
    (root / "rai.toml").write_text(
        '[project]\nname = "p"\n[models]\nembedding = "ollama/e2"\n'
    )
    project = load_project(root)
    assert project.models.reading == "ollama/from-local"
    assert project.models.embedding == "ollama/e2"
    sources = {(s, k): src for s, k, _, src in describe(project)}
    assert sources[("models", "reading")] == "config.local.toml"
    assert sources[("models", "embedding")] == "rai.toml"
    assert sources[("models", "num_ctx")] == cfg.BUILTIN


def test_writing_directory_local_config_takes_precedence_over_harness(
    tmp_path, monkeypatch
):
    harness_cfg = tmp_path / "harness" / "config.toml"
    harness_local = tmp_path / "harness" / "config.local.toml"
    harness_cfg.parent.mkdir(parents=True)
    harness_cfg.write_text(
        '[models]\nreading = "ollama/base"\n'
        'summarising = "ollama/base"\nresearch = "ollama/base"\n'
        'sparring = "ollama/base"\nembedding = "ollama/base-embed"\n'
    )
    harness_local.write_text(
        '[models]\nreading = "ollama/harness-local"\n'
        'summarising = "ollama/harness-local"\n'
        '[ollama]\nhost = "http://harness-local:11434"\n'
    )
    monkeypatch.setattr("rai.config.CONFIG_FILE", harness_cfg)
    monkeypatch.setattr("rai.config.LOCAL_CONFIG_FILE", harness_local)

    writing = tmp_path / "writing"
    writing.mkdir()
    (writing / "config.local.toml").write_text(
        '[models]\nreading = "ollama/writing-local"\n'
        'research = "ollama/writing-local"\n'
        '[ollama]\nhost = "http://writing-local:11434"\n'
    )
    proj = writing / "essay"
    proj.mkdir()
    (proj / "rai.toml").write_text(
        '[project]\nname = "essay"\n'
        '[models]\nresearch = "ollama/project-rai"\n'
    )
    (proj / "config.local.toml").write_text(
        '[models]\nsparring = "ollama/project-local"\n'
    )

    loaded = load_project(proj)
    assert loaded.models.reading == "ollama/writing-local"
    assert loaded.models.summarising == "ollama/harness-local"
    assert loaded.models.research == "ollama/project-rai"
    assert loaded.models.sparring == "ollama/project-local"
    assert loaded.ollama.host == "http://writing-local:11434"

    # Outside a project in the writing directory, `rai new` / harness settings
    # pick up writing/config.local.toml automatically.
    harness_settings = load_harness_settings(start=writing)
    assert harness_settings.models.reading == "ollama/writing-local"
    assert harness_settings.ollama.host == "http://writing-local:11434"


def test_local_env_precedence_project_over_writing_over_harness(
    tmp_path, monkeypatch
):
    harness_env = tmp_path / "harness.env"
    harness_env.write_text(
        "OPENALEX_API_KEY=from_harness\n"
        "UNPAYWALL_EMAIL=harness@example.org\n"
        "TINYFISH_API_KEY=from_harness\n"
    )
    monkeypatch.setattr("rai.config.ENV_FILE", harness_env)

    writing = tmp_path / "writing"
    writing.mkdir()
    (writing / ".env").write_text(
        "OPENALEX_API_KEY=from_writing\nUNPAYWALL_EMAIL=writing@example.org\n"
    )
    proj = writing / "essay"
    proj.mkdir()
    (proj / "rai.toml").write_text('[project]\nname = "essay"\n')
    (proj / ".env").write_text("OPENALEX_API_KEY=from_project\n")

    for var in (
        "OPENALEX_API_KEY",
        "UNPAYWALL_EMAIL",
        "TINYFISH_API_KEY",
        "OPENCODE_API_KEY",
    ):
        monkeypatch.delenv(var, raising=False)
    monkeypatch.setenv("OPENCODE_API_KEY", "from_shell")

    load_project(proj)
    import os

    assert os.environ["OPENCODE_API_KEY"] == "from_shell"
    assert os.environ["OPENALEX_API_KEY"] == "from_project"
    assert os.environ["UNPAYWALL_EMAIL"] == "writing@example.org"
    assert os.environ["TINYFISH_API_KEY"] == "from_harness"


def test_project_template_gitignores_local_env_and_local_config(project):
    gitignore = (project.root / ".gitignore").read_text()
    assert ".env" in gitignore
    assert "config.local.toml" in gitignore


@pytest.mark.parametrize(
    "toml, fragment",
    [
        ('[models]\nchatt = "x"\n', "unknown setting [models] chatt"),
        ('[models]\nchat = "x"\n', "was replaced by [models] reading"),
        ('[models]\nembed = "x"\n', "was replaced by [models] embedding"),
        ('[models]\nembed_dims = 8\n', "was replaced by [models] embedding_dims"),
        ('[models]\nreading = "anthropic/x"\n', "unknown provider 'anthropic'"),
        ('[models]\nembedding = "ollama/e#low"\n', "can't have a #variant"),
        ("[modles]\nreading = 'x'\n", "unknown section [modles]"),
        ('[models]\nnum_ctx = "big"\n', "num_ctx should be a int"),
        ("[models]\nnum_ctx = -1\n", "num_ctx must be 0"),
        ("[limits]\nunit_read_workers = 0\n", "unit_read_workers must be at least 1"),
        ('[models]\nquery_template = "no placeholder"\n', "must contain {query}"),
        ('[models]\ndocument_template = "none"\n', "must contain {text}"),
        ('[ollama]\nhost = " "\n', "host can't be empty"),
        ("[opencode]\nrai_command = 3\n", "rai_command should be a list"),
    ],
)
def test_bad_settings_are_rejected_with_a_useful_message(tmp_path, toml, fragment):
    root = tmp_path / "p"
    root.mkdir()
    (root / "rai.toml").write_text(toml)
    with pytest.raises(ConfigError) as err:
        load_project(root)
    assert fragment in str(err.value)
    assert "rai.toml" in str(err.value) or "rai config" in str(err.value)


def test_unit_read_workers_is_loaded(tmp_path):
    root = tmp_path / "p"
    root.mkdir()
    (root / "rai.toml").write_text("[limits]\nunit_read_workers = 2\n")
    assert load_project(root).limits.unit_read_workers == 2


# The Ollama address ---------------------------------------------------------
@pytest.mark.parametrize(
    "given, expected",
    [
        ("http://127.0.0.1:11434", "http://127.0.0.1:11434"),
        ("127.0.0.1:11435", "http://127.0.0.1:11435"),
        ("http://localhost:11435/", "http://localhost:11435"),
        ("http://localhost:11435/v1", "http://localhost:11435"),
        ("https://gpu.example.org/v1/", "https://gpu.example.org"),
    ],
)
def test_host_forms_are_normalised(given, expected):
    assert normalise_host(given) == expected


def test_host_env_override_and_opencode_address(project, monkeypatch):
    project.ollama.host = "127.0.0.1:11435"
    assert ollama_host(project) == "http://127.0.0.1:11435"
    assert opencode_base_url(project) == "http://127.0.0.1:11435/v1"
    monkeypatch.setenv("RAI_OLLAMA_HOST", "http://other:1")
    assert ollama_host(project) == "http://other:1"
    assert opencode_base_url(project) == "http://127.0.0.1:11435/v1"  # file only
    project.ollama.opencode_base_url = "http://elsewhere:2/v1/"
    assert opencode_base_url(project) == "http://elsewhere:2/v1"


def test_the_ollama_clis_own_variable_is_not_read(project, monkeypatch):
    monkeypatch.setenv("OLLAMA_HOST", "10.9.9.9:1")
    assert ollama_host(project) == "http://127.0.0.1:11434"


# Model references ------------------------------------------------------------
def test_model_references_parse_bare_ollama_and_provider_forms():
    assert parse_ref("qwen3:8b").provider == "ollama"
    assert parse_ref("ollama/qwen3:8b").model == "qwen3:8b"
    go = parse_ref("opencode-go/qwen3.8-max#high")
    assert (go.provider, go.model, go.variant) == (
        "opencode-go",
        "qwen3.8-max",
        "high",
    )
    with pytest.raises(ConfigError, match="unknown provider"):
        parse_ref("anthropic/claude")
    with pytest.raises(ConfigError, match="empty #variant"):
        parse_ref("ollama/qwen3:8b#")
    assert parse_ref("ollama / qwen3:8b").model == "qwen3:8b"


# What the model calls send --------------------------------------------------
class FakeResponse:
    status_code = 200
    text = ""

    def json(self):
        return {"message": {"content": "{}"}}


@pytest.mark.parametrize("num_ctx, expected", [(131072, {"num_ctx": 131072}), (0, {})])
def test_num_ctx_is_sent_only_when_set(project, monkeypatch, num_ctx, expected):
    from rai import llm

    seen = []
    monkeypatch.setattr(
        llm,
        "_post",
        lambda p, payload, stage: seen.append(payload) or FakeResponse(),
    )
    project.models.num_ctx = num_ctx
    llm.chat(project, "s", "u", stage="reading")
    assert seen[0]["options"] == expected
    assert seen[0]["model"] == "qwen3.8-flash-next:125b-a6b-q4_K_M"


def test_embedding_templates_wrap_queries_and_documents(project, monkeypatch):
    seen = []
    dims = project.models.embedding_dims

    def fake_request(p, batch, interactive=False):
        seen.append(list(batch))
        return [[1.0] * dims for _ in batch]

    monkeypatch.setattr("rai.embed._request", fake_request)
    embed_texts(project, ["a passage"])
    embed_query(project, "a question")
    assert seen[0] == ["a passage"]  # default: documents are not wrapped
    assert seen[1] == [
        "Instruct: Given a question about a body of texts, retrieve passages that "
        "answer it\nQuery: a question"
    ]
    project.models.document_template = "search_document: {text}"
    project.models.query_template = "search_query: {query}"
    embed_texts(project, ["a passage"])
    embed_query(project, "a question")
    assert seen[2] == ["search_document: a passage"]
    assert seen[3] == ["search_query: a question"]
    assert isinstance(embed_texts(project, ["x"]), np.ndarray)


def test_index_refuses_a_changed_embedding_setup(project):
    store = Store(project)
    store.check_embedding_model("ollama/m", 1024, "{text}")
    # No chunks yet: changing the setup is safe and just records the new one.
    store.check_embedding_model("ollama/m", 1024, "search_document: {text}")
    store.conn.execute(
        "INSERT INTO chunks(source_id, kind, embedding) VALUES(NULL, 'text', ?)",
        (np.zeros(1024, dtype=np.float32).tobytes(),),
    )
    store.conn.commit()
    store.check_embedding_model("ollama/m", 1024, "search_document: {text}")
    with pytest.raises(RuntimeError, match="--reembed"):
        store.check_embedding_model("ollama/m", 1024, "{text}")
    with pytest.raises(RuntimeError, match="--reembed"):
        store.check_embedding_model("opencode-go/m", 1024, "search_document: {text}")
    store.close()


# Rendering and sync ---------------------------------------------------------
def test_defaults_render_the_stage_models(project):
    config = jsonc.load(project.root / "opencode.jsonc")
    assert config["model"] == project.models.research
    provider = config["providers"]["ollama"]
    assert provider["package"] == "@opencode/ai/providers/openai-compatible"
    assert provider["settings"]["baseURL"] == "http://127.0.0.1:11434/v1"
    local_model = parse_ref(project.models.research).model
    model = provider["models"][local_model]
    assert model["modelID"] == local_model
    assert model["variants"] == [{"id": "quick", "body": {"reasoning_effort": "low"}}]
    assert config["mcp"]["servers"]["rai"]["command"] == [
        "uv", "run", "--project", str(cfg.HARNESS_ROOT), "rai",
        "--project", ".", "serve",
    ]  # fmt: skip
    agents = project.root / ".opencode" / "agents"
    assert f'model: "{project.models.research}"' in (
        agents / "peer.md"
    ).read_text()
    assert f'model: "{project.models.sparring}"' in (
        agents / "critic.md"
    ).read_text()
    assert not (agents / "reader.md").exists()
    hook = (project.root / ".githooks" / "post-commit").read_text()
    assert f"RAI='uv run --project {cfg.HARNESS_ROOT} rai'" in hook


def test_opencode_go_stages_need_no_generated_provider_block(project):
    add_to_rai_toml(
        project,
        '[models]\nreading = "opencode-go/reader"\n'
        'summarising = "opencode-go/summary"\n'
        'research = "ollama/local-research"\n'
        'sparring = "opencode-go/sparring"\n',
    )
    assert cli(project, "sync").exit_code == 0
    config = jsonc.load(project.root / "opencode.jsonc")
    assert config["model"] == "ollama/local-research"
    assert set(config["providers"]["ollama"]["models"]) == {"local-research"}
    assert "opencode-go" not in config["providers"]
    agents = project.root / ".opencode" / "agents"
    assert 'model: "ollama/local-research"' in (agents / "peer.md").read_text()
    assert 'model: "opencode-go/sparring"' in (agents / "critic.md").read_text()


def test_bare_stage_refs_render_with_their_provider(project):
    add_to_rai_toml(
        project,
        '[models]\nreading = "qwen3:8b"\nresearch = "qwen3:8b"\n'
        'sparring = "qwen3:8b"\n',
    )
    assert cli(project, "sync").exit_code == 0
    config = jsonc.load(project.root / "opencode.jsonc")
    assert config["model"] == "ollama/qwen3:8b"
    assert "qwen3:8b" in config["providers"]["ollama"]["models"]
    agents = project.root / ".opencode" / "agents"
    assert 'model: "ollama/qwen3:8b"' in (agents / "peer.md").read_text()
    assert 'model: "ollama/qwen3:8b"' in (agents / "critic.md").read_text()


def test_an_all_go_project_needs_no_provider_blocks(project):
    add_to_rai_toml(
        project,
        '[models]\nreading = "opencode-go/reader"\n'
        'summarising = "opencode-go/summary"\n'
        'research = "opencode-go/research"\n'
        'sparring = "opencode-go/sparring"\n'
        'embedding = "opencode-go/embedding"\n',
    )
    assert cli(project, "sync").exit_code == 0
    config = jsonc.load(project.root / "opencode.jsonc")
    assert config["providers"] == {}
    assert config["model"] == "opencode-go/research"


def test_a_fresh_project_is_in_sync(project):
    result = cli(project, "sync", "--check")
    assert result.exit_code == 0, result.output
    assert "up to date" in result.output


def test_changing_settings_then_syncing_updates_every_generated_value(project):
    add_to_rai_toml(
        project,
        '[ollama]\nhost = "127.0.0.1:11435"\n'
        '[models]\nreading = "ollama/reader-model"\n'
        'summarising = "ollama/summary-model"\n'
        'research = "ollama/research-model"\n'
        'sparring = "ollama/sparring-model"\n'
        'embedding = "ollama/embed-model"\n'
        '[opencode]\nquick_variant = "fast"\n'
        'quick_reasoning_effort = ""\nrai_command = ["rai"]\n',
    )
    check = cli(project, "sync", "--check")
    assert check.exit_code == 1 and "opencode.jsonc" in check.output
    assert cli(project, "sync").exit_code == 0
    assert cli(project, "sync", "--check").exit_code == 0

    config = jsonc.load(project.root / "opencode.jsonc")
    assert config["model"] == "ollama/research-model"
    provider = config["providers"]["ollama"]
    assert provider["settings"]["baseURL"] == "http://127.0.0.1:11435/v1"
    assert provider["models"]["research-model"]["modelID"] == "research-model"
    assert provider["models"]["research-model"]["variants"] == [
        {"id": "fast", "body": {}}
    ]
    assert set(provider["models"]) == {
        "research-model",
        "sparring-model",
    }
    assert config["mcp"]["servers"]["rai"]["command"] == [
        "rai", "--project", ".", "serve",
    ]  # fmt: skip
    agents = project.root / ".opencode" / "agents"
    assert 'model: "ollama/research-model"' in (
        agents / "peer.md"
    ).read_text()
    assert 'model: "ollama/sparring-model"' in (
        agents / "critic.md"
    ).read_text()
    assert "RAI='rai'" in (project.root / ".githooks" / "post-commit").read_text()
    # only the model line of an agent changes; its instructions stay as they were
    assert "You are the Peer" in (agents / "peer.md").read_text()


def test_hand_edited_generated_files_are_not_overwritten(project):
    path = project.root / "opencode.jsonc"
    path.write_text(path.read_text() + "// my own note\n")
    add_to_rai_toml(project, '[models]\nresearch = "ollama/other-model"\n')
    result = cli(project, "sync")
    assert result.exit_code == 1 and "edited by hand" in result.output
    assert "my own note" in path.read_text()
    assert "other-model" not in path.read_text()
    assert "other-model" in (project.root / "opencode.jsonc.rai-new").read_text()
    forced = cli(project, "sync", "--force")
    assert forced.exit_code == 0
    assert "other-model" in path.read_text()
    assert not (project.root / "opencode.jsonc.rai-new").exists()


def test_sync_all_covers_every_project_in_projects(tmp_path, monkeypatch):
    projects_dir = tmp_path / "projects"
    projects_dir.mkdir()
    monkeypatch.setattr("rai.cli.PROJECTS_DIR", projects_dir)
    monkeypatch.chdir(projects_dir)
    for name in ("alpha", "beta"):
        assert runner.invoke(app, ["new", name, "--no-git"]).exit_code == 0
    shared = tmp_path / "config.toml"
    shared.write_text(
        '[ollama]\nhost = "http://gpu:9"\n'
        '[models]\nreading = "ollama/local"\nsummarising = "ollama/local"\n'
        'research = "ollama/local"\nsparring = "ollama/local"\n'
        'embedding = "ollama/local-embed"\n'
    )
    monkeypatch.setattr("rai.config.CONFIG_FILE", shared)
    result = runner.invoke(app, ["sync", "--all"])
    assert result.exit_code == 0, result.output
    for name in ("alpha", "beta"):
        text = (tmp_path / "projects" / name / "opencode.jsonc").read_text()
        assert "http://gpu:9/v1" in text


def test_config_command_shows_values_and_sources(project):
    add_to_rai_toml(project, '[models]\nsummarising = "ollama/mine"\n')
    out = cli(project, "config").output
    assert "[models] summarising = 'ollama/mine'   <- rai.toml" in out
    assert "[models] num_ctx = 262144   <- built-in default" in out
    assert "OpenCode reaches it at http://127.0.0.1:11434/v1" in out


# doctor ---------------------------------------------------------------------
class FakeTags:
    def json(self):
        return {"models": [{"name": "qwen3.6:27b"}, {"name": "gemma4:31b"}]}


def test_doctor_lists_what_the_server_has_when_a_name_is_missing(project, monkeypatch):
    monkeypatch.setattr("httpx.get", lambda *a, **k: FakeTags())
    monkeypatch.setenv("OLLAMA_HOST", "127.0.0.1:11434")
    out = cli(project, "doctor").output
    assert (
        "FIX  reading model ollama/qwen3.8-flash-next:125b-a6b-q4_K_M" in out
    )
    assert "the server has: gemma4:31b, qwen3.6:27b" in out
    assert "rai ignores it" in out


def test_doctor_flags_project_files_that_lag_the_settings(project, monkeypatch):
    monkeypatch.setattr("httpx.get", lambda *a, **k: FakeTags())
    add_to_rai_toml(project, '[models]\nresearch = "ollama/qwen3.6:27b"\n')
    out = cli(project, "doctor").output
    assert "ok   research model ollama/qwen3.6:27b" in out
    assert "FIX  opencode.jsonc, agent models and git hook match the settings" in out
    assert "run `rai sync`" in out


class FakeGoModels:
    def raise_for_status(self):
        pass

    def json(self):
        return {
            "data": [
                {"id": "reader"},
                {"id": "summary"},
                {"id": "research"},
                {"id": "sparring"},
                {"id": "embedding"},
            ]
        }


def test_doctor_checks_every_go_stage_and_the_key(project, monkeypatch):
    add_to_rai_toml(
        project,
        '[models]\nreading = "opencode-go/reader"\n'
        'summarising = "opencode-go/summary"\n'
        'research = "opencode-go/research"\n'
        'sparring = "opencode-go/sparring"\n'
        'embedding = "opencode-go/embedding"\n',
    )
    assert cli(project, "sync").exit_code == 0
    monkeypatch.setenv("OPENCODE_API_KEY", "test-key")
    monkeypatch.setattr("httpx.get", lambda *a, **k: FakeGoModels())
    out = cli(project, "doctor").output
    assert "ok   OpenCode Go key set" in out
    assert "ok   reading model opencode-go/reader" in out
    assert "ok   embedding model opencode-go/embedding" in out


def test_doctor_outside_a_project_uses_the_harness_settings(tmp_path, monkeypatch):
    monkeypatch.setattr("httpx.get", lambda *a, **k: FakeTags())
    monkeypatch.chdir(tmp_path)
    out = runner.invoke(app, ["doctor"]).output
    assert "Using the harness settings" in out


def test_serve_reports_a_bad_setting_plainly_instead_of_crashing(project):
    add_to_rai_toml(project, '[models]\nchatt = "x"\n')
    result = cli(project, "serve")
    assert result.exit_code == 1
    assert "unknown setting [models] chatt" in result.output
    assert "Traceback" not in result.output


# The paper search ------------------------------------------------------
def papers_code(project):
    config = jsonc.load(project.root / "opencode.jsonc")
    command = config["mcp"]["servers"]["papers"]["command"]
    assert command[:5] == [
        "uvx",
        "--from",
        "paper-search-mcp==0.1.4",
        "--with",
        "mcp<2",
    ]
    assert command[5:7] == ["python", "-c"]
    compile(command[7], "<papers launcher>", "exec")  # the generated code is valid
    return command[7]


def test_the_paper_search_server_is_started_with_the_default_sources(project):
    code = papers_code(project)
    assert "ALL_SOURCES[:] = ['openalex', 'crossref', 'doaj', 'core', 'ssrn']" in code
    for excluded in ("arxiv", "biorxiv", "medrxiv", "pubmed", "dblp"):
        assert excluded not in code


def test_changing_the_paper_sources_follows_through_sync(project):
    add_to_rai_toml(project, '[scout]\npaper_sources = ["crossref", "hal"]')
    assert cli(project, "sync").exit_code == 0
    assert "ALL_SOURCES[:] = ['crossref', 'hal']" in papers_code(project)


@pytest.mark.parametrize(
    "toml, fragment",
    [
        ('[scout]\npaper_sources = ["arxv"]\n', "unknown sources ['arxv']"),
        ("[scout]\npaper_sources = []\n", "can't be empty"),
        ('[scout]\nsources = ["crossref"]\n', "unknown setting [scout] sources"),
    ],
)
def test_bad_paper_sources_are_rejected(tmp_path, toml, fragment):
    root = tmp_path / "p"
    root.mkdir()
    (root / "rai.toml").write_text(toml)
    with pytest.raises(ConfigError) as err:
        load_project(root)
    assert fragment in str(err.value)


def test_local_settings_are_searched_in_the_project_and_its_parent_only(
    tmp_path, monkeypatch
):
    from pathlib import Path

    from rai.config import _search_dirs

    outer = tmp_path / "outer"
    writing = outer / "writing"
    project = writing / "essay"
    (project / "drafts").mkdir(parents=True)
    (project / "rai.toml").write_text("")
    monkeypatch.setattr("rai.config._SEARCH_CEILING", tmp_path)

    assert _search_dirs(project) == [project.resolve(), writing.resolve()]
    # From a folder inside the project, the walk still stops at the writing dir.
    drafts = (project / "drafts").resolve()
    assert _search_dirs(drafts) == [drafts, project.resolve(), writing.resolve()]
    assert _search_dirs(project, include_start=False) == [writing.resolve()]
    assert outer.resolve() not in _search_dirs(project)

    # Outside a project the search stops before the home folder.
    home = outer.resolve()
    monkeypatch.setattr(Path, "home", staticmethod(lambda: home))
    elsewhere = writing / "scratch"
    elsewhere.mkdir()
    found = _search_dirs(elsewhere)
    assert found == [elsewhere.resolve(), writing.resolve()]
    assert home not in found


def test_a_stray_env_above_the_writing_directory_is_ignored(tmp_path, monkeypatch):
    from rai.config import load_env

    writing = tmp_path / "writing"
    project = writing / "essay"
    project.mkdir(parents=True)
    (project / "rai.toml").write_text("")
    (tmp_path / ".env").write_text("RAI_STRAY_KEY=leaked\n")
    (writing / ".env").write_text("RAI_WRITING_KEY=ok\n")
    monkeypatch.setattr("rai.config._SEARCH_CEILING", tmp_path)
    monkeypatch.delenv("RAI_STRAY_KEY", raising=False)
    monkeypatch.delenv("RAI_WRITING_KEY", raising=False)
    load_env(start=project)
    import os

    assert os.environ.get("RAI_WRITING_KEY") == "ok"
    assert os.environ.get("RAI_STRAY_KEY") is None


def test_the_rai_server_gets_explicit_timeouts_and_the_others_do_not(project):
    config = jsonc.load(project.root / "opencode.jsonc")
    servers = config["mcp"]["servers"]
    assert servers["rai"]["timeout"] == {"startup": 120000, "execution": 900000}
    # Not the deprecated integer forms, and not on the servers rai does not own.
    assert "timeout" not in config["mcp"]
    assert "experimental" not in config
    assert "timeout" not in servers["zotero"] and "timeout" not in servers["papers"]


def _older_opencode_jsonc(project):
    """Make the project look as if it was generated before the timeouts existed:
    the file without them, recorded as exactly what rai last wrote."""
    import json as json_module

    from rai import render

    path = project.root / "opencode.jsonc"
    drop = ("timeout", "Long tools", "seconds. Milliseconds")
    older = "\n".join(
        line for line in path.read_text().splitlines()
        if not any(word in line for word in drop)
    ).replace('"codemode": false,\n', '"codemode": false\n', 1)
    path.write_text(older)
    records = render._load_records(project)
    records["opencode.jsonc"] = {"sha": render._sha(older), "body": ""}
    render._records_path(project).write_text(json_module.dumps({"files": records}))
    assert "timeout" not in jsonc.load(path)["mcp"]["servers"]["rai"]
    return path


def test_sync_brings_the_timeouts_to_an_untouched_existing_project(project):
    from rai.render import sync_project

    path = _older_opencode_jsonc(project)
    sync_project(project)
    rai = jsonc.load(path)["mcp"]["servers"]["rai"]
    assert rai["timeout"] == {"startup": 120000, "execution": 900000}
    assert not (project.root / "opencode.jsonc.rai-new").exists()


def test_a_hand_edited_opencode_jsonc_gets_the_timeouts_beside_it(project):
    from rai.render import sync_project

    path = _older_opencode_jsonc(project)
    path.write_text(path.read_text() + "\n// my own note\n")  # edited by hand
    sync_project(project)
    assert "timeout" not in jsonc.load(path)["mcp"]["servers"]["rai"]
    fresh = jsonc.load(project.root / "opencode.jsonc.rai-new")
    assert fresh["mcp"]["servers"]["rai"]["timeout"]["execution"] == 900000
