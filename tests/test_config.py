"""Settings: validation, the embedding address, and what they render."""

import numpy as np
import pytest
from typer.testing import CliRunner

from rai import config as cfg
from rai import jsonc
from rai.cli import app
from rai.config import (
    ConfigError,
    describe,
    load_project,
    model_identity,
    normalise_host,
    ollama_host,
    parse_agent_ref,
    parse_ref,
    same_model,
)
from rai.embed import embed_query, embed_texts
from rai.store import Store

runner = CliRunner()


def cli(project, *args):
    return runner.invoke(app, ["--project", str(project.root), *args])


def add_to_rai_toml(project, text):
    path = project.root / "rai.toml"
    path.write_text(path.read_text() + "\n" + text + "\n")


# One project file -----------------------------------------------------------
def test_rai_toml_overrides_builtin_defaults_and_reports_its_source(tmp_path):
    root = tmp_path / "p"
    root.mkdir()
    (root / "rai.toml").write_text(
        '[project]\nname = "p"\n'
        '[models]\nreading = "opencode-go/mine"\n'
        '[ollama]\nhost = "http://127.0.0.1:11435"\n'
    )
    project = load_project(root)
    assert project.models.reading == "opencode-go/mine"
    assert project.ollama.host == "http://127.0.0.1:11435"
    sources = {(s, k): src for s, k, _, src in describe(project)}
    assert sources[("models", "reading")] == "rai.toml"
    assert sources[("models", "summarising")] == "built-in default"
    assert sources[("ollama", "host")] == "rai.toml"


def test_env_precedence_project_over_global_and_shell(tmp_path, monkeypatch):
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "xdg"))
    global_env = tmp_path / "xdg" / "rai" / "env"
    global_env.parent.mkdir(parents=True)
    global_env.write_text(
        "OPENALEX_API_KEY=from_global\n"
        "UNPAYWALL_EMAIL=global@example.org\n"
        "TINYFISH_API_KEY=from_global\n"
        "OPENCODE_API_KEY=from_global\n"
    )

    project = tmp_path / "essay"
    project.mkdir()
    (project / "rai.toml").write_text('[project]\nname = "essay"\n')
    (project / ".env").write_text(
        "OPENALEX_API_KEY=from_project\nOPENCODE_API_KEY=from_project\n"
    )
    (tmp_path / ".env").write_text("RAI_PARENT_KEY=leaked\n")

    harness = tmp_path / "rai-install"
    harness.mkdir()
    (harness / ".env").write_text("RAI_HARNESS_KEY=leaked\n")
    monkeypatch.setattr("rai.config.HARNESS_ROOT", harness)

    for var in (
        "OPENALEX_API_KEY",
        "UNPAYWALL_EMAIL",
        "TINYFISH_API_KEY",
        "OPENCODE_API_KEY",
        "RAI_PARENT_KEY",
        "RAI_HARNESS_KEY",
    ):
        monkeypatch.delenv(var, raising=False)
    monkeypatch.setenv("OPENCODE_API_KEY", "from_shell")

    load_project(project)
    import os

    assert os.environ["OPENCODE_API_KEY"] == "from_shell"
    assert os.environ["OPENALEX_API_KEY"] == "from_project"
    assert os.environ["UNPAYWALL_EMAIL"] == "global@example.org"
    assert os.environ["TINYFISH_API_KEY"] == "from_global"
    assert os.environ.get("RAI_PARENT_KEY") is None
    assert os.environ.get("RAI_HARNESS_KEY") is None


def test_global_env_uses_xdg_config_home_and_defaults_to_home_config(
    tmp_path, monkeypatch
):
    from rai.config import global_env_file

    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "xdg"))
    assert global_env_file() == tmp_path / "xdg" / "rai" / "env"

    monkeypatch.setenv("XDG_CONFIG_HOME", "relative")
    monkeypatch.setattr("pathlib.Path.home", staticmethod(lambda: tmp_path / "home"))
    assert global_env_file() == tmp_path / "home" / ".config" / "rai" / "env"


def test_global_env_is_loaded_without_a_project(tmp_path, monkeypatch):
    from rai.config import load_env

    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "xdg"))
    env_file = tmp_path / "xdg" / "rai" / "env"
    env_file.parent.mkdir(parents=True)
    env_file.write_text("RAI_GLOBAL_KEY=yes\n")
    (env_file.parent / ".env").write_text("RAI_DOT_ENV_KEY=leaked\n")
    cwd = tmp_path / "work"
    cwd.mkdir()
    (cwd / ".env").write_text("RAI_CWD_KEY=leaked\n")
    monkeypatch.chdir(cwd)
    for key in ("RAI_GLOBAL_KEY", "RAI_DOT_ENV_KEY", "RAI_CWD_KEY"):
        monkeypatch.delenv(key, raising=False)

    load_env()
    import os

    assert os.environ["RAI_GLOBAL_KEY"] == "yes"
    assert os.environ.get("RAI_DOT_ENV_KEY") is None
    assert os.environ.get("RAI_CWD_KEY") is None


def test_load_defaults_can_skip_env_loading(tmp_path, monkeypatch):
    from rai.config import load_defaults

    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "xdg"))
    env_file = tmp_path / "xdg" / "rai" / "env"
    env_file.parent.mkdir(parents=True)
    env_file.write_text("RAI_DEFAULTS_KEY=loaded\n")
    monkeypatch.delenv("RAI_DEFAULTS_KEY", raising=False)
    import os

    load_defaults(load_env_file=False)
    assert os.environ.get("RAI_DEFAULTS_KEY") is None
    load_defaults()
    assert os.environ["RAI_DEFAULTS_KEY"] == "loaded"


def test_repeated_env_loads_do_not_override_earlier_values(tmp_path, monkeypatch):
    from rai.config import load_env

    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "xdg"))
    first = tmp_path / "first"
    second = tmp_path / "second"
    for root, value in ((first, "first"), (second, "second")):
        root.mkdir()
        (root / ".env").write_text(f"RAI_PROJECT_KEY={value}\n")
    import os

    monkeypatch.delenv("RAI_PROJECT_KEY", raising=False)
    load_env(first)
    load_env(second)
    assert os.environ["RAI_PROJECT_KEY"] == "first"


def test_env_file_accepts_export_prefix(tmp_path, monkeypatch):
    from rai.config import load_env

    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "xdg"))
    env_file = tmp_path / "xdg" / "rai" / "env"
    env_file.parent.mkdir(parents=True)
    env_file.write_text("export RAI_EXPORT_KEY=yes\n")
    monkeypatch.delenv("RAI_EXPORT_KEY", raising=False)

    load_env()
    import os

    assert os.environ["RAI_EXPORT_KEY"] == "yes"


def test_project_env_overrides_global_on_a_fresh_load(tmp_path, monkeypatch):
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "xdg"))
    global_env = tmp_path / "xdg" / "rai" / "env"
    global_env.parent.mkdir(parents=True)
    global_env.write_text("RAI_LAYER_KEY=global\n")
    project = tmp_path / "essay"
    project.mkdir()
    (project / "rai.toml").write_text("")
    (project / ".env").write_text("RAI_LAYER_KEY=project\n")
    monkeypatch.delenv("RAI_LAYER_KEY", raising=False)

    load_project(project)
    import os

    assert os.environ["RAI_LAYER_KEY"] == "project"


def test_project_envs_load_independently_when_the_environment_is_clear(
    tmp_path, monkeypatch
):
    from rai.config import load_env

    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "xdg"))
    first = tmp_path / "first"
    second = tmp_path / "second"
    for root, value in ((first, "first"), (second, "second")):
        root.mkdir()
        (root / ".env").write_text(f"RAI_PROJECT_KEY={value}\n")
    import os

    monkeypatch.delenv("RAI_PROJECT_KEY", raising=False)
    load_env(first)
    assert os.environ["RAI_PROJECT_KEY"] == "first"

    monkeypatch.delenv("RAI_PROJECT_KEY")
    load_env(second)
    assert os.environ["RAI_PROJECT_KEY"] == "second"


def test_project_template_gitignores_local_env(project):
    gitignore = (project.root / ".gitignore").read_text()
    assert ".env" in gitignore


@pytest.mark.parametrize(
    "toml, fragment",
    [
        ('[models]\nchatt = "x"\n', "unknown setting [models] chatt"),
        ('[models]\nreading = "anthropic/x"\n', "unknown provider 'anthropic'"),
        ('[agents]\npeer = "local"\n', "must be provider/model"),
        ('[models]\nembedding = "opencode-go/e"\n', "must use ollama"),
        ('[models]\nembedding = "commandcode/e"\n', "must use ollama"),
        ('[models]\nreading = "opencode-go/m#high"\n', "can't have a #variant"),
        ('[models]\nembedding = "ollama/e#low"\n', "can't have a #variant"),
        ('[agents]\ncritic = "opencode-go/m#"\n', "empty #variant"),
        ("[modles]\nreading = 'x'\n", "unknown section [modles]"),
        ("[limits]\nunit_read_workers = 0\n", "unit_read_workers must be at least 1"),
        (
            "[limits]\ndeep_read_max_units = 0\n",
            "deep_read_max_units must be at least 1",
        ),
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


def test_host_env_override(project, monkeypatch):
    project.ollama.host = "127.0.0.1:11435"
    assert ollama_host(project) == "http://127.0.0.1:11435"
    monkeypatch.setenv("RAI_OLLAMA_HOST", "http://other:1")
    assert ollama_host(project) == "http://other:1"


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
    with pytest.raises(ConfigError, match="empty #variant"):
        parse_ref("ollama/qwen3:8b#")
    with pytest.raises(ConfigError, match="more than one #variant"):
        parse_ref("ollama/qwen3:8b#a#b")
    assert parse_ref("ollama / qwen3:8b").model == "qwen3:8b"


def test_agent_refs_accept_any_provider_and_slashes():
    claude = parse_agent_ref("openrouter/anthropic/claude-sonnet-5.5#high")
    assert (claude.provider, claude.model, claude.variant) == (
        "openrouter",
        "anthropic/claude-sonnet-5.5",
        "high",
    )
    with pytest.raises(ConfigError, match="must be provider/model"):
        parse_agent_ref("claude-sonnet-5.5")
    with pytest.raises(ConfigError, match="needs a provider"):
        parse_agent_ref("/claude-sonnet-5.5")


def test_model_identity_normalises_bare_ollama_and_ignores_variants():
    assert model_identity("qwen3:8b") == model_identity("ollama/qwen3:8b")
    assert same_model("qwen3:8b", "ollama/qwen3:8b")
    assert same_model("opencode-go/m#high", "opencode-go/m")
    assert not same_model("ollama/m", "opencode-go/m")


# What the model calls send --------------------------------------------------
def test_embedding_templates_wrap_queries_and_documents(project, monkeypatch):
    seen = []
    dims = project.models.embedding_dims

    def fake_request(self, p, ref, batch, *, interactive=False):
        seen.append(list(batch))
        return [[1.0] * dims for _ in batch]

    monkeypatch.setattr("rai.providers.OllamaProvider.embed", fake_request)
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
    with pytest.raises(RuntimeError, match="rai reembed"):
        store.check_embedding_model("ollama/m", 1024, "{text}")
    with pytest.raises(RuntimeError, match="rai reembed"):
        store.check_embedding_model("ollama/m2", 1024, "search_document: {text}")
    store.close()


# Rendering and sync ---------------------------------------------------------
def test_defaults_render_the_stage_models(project):
    config = jsonc.load(project.root / "opencode.jsonc")
    assert config["model"] == project.agents.peer
    assert "providers" not in config
    assert config["mcp"]["servers"]["rai"]["command"] == [
        "uv", "run", "--project", str(cfg.HARNESS_ROOT), "rai",
        "--project", ".", "serve",
    ]  # fmt: skip
    agents = project.root / ".opencode" / "agents"
    assert f'model: "{project.agents.peer}"' in (agents / "peer.md").read_text()
    assert f'model: "{project.agents.critic}"' in (agents / "critic.md").read_text()
    assert not (agents / "reader.md").exists()
    hook = (project.root / ".githooks" / "post-commit").read_text()
    assert f"RAI='uv run --project {cfg.HARNESS_ROOT} rai'" in hook


def test_opencode_stages_need_no_generated_provider_block(project):
    add_to_rai_toml(
        project,
        '[models]\nreading = "opencode-go/reader"\n'
        'summarising = "opencode-go/summary"\n'
        '[agents]\npeer = "opencode-go/local-research"\n'
        'critic = "opencode-go/sparring"\n',
    )
    assert cli(project, "sync").exit_code == 0
    config = jsonc.load(project.root / "opencode.jsonc")
    assert config["model"] == "opencode-go/local-research"
    assert "providers" not in config
    agents = project.root / ".opencode" / "agents"
    assert 'model: "opencode-go/local-research"' in (agents / "peer.md").read_text()
    assert 'model: "opencode-go/sparring"' in (agents / "critic.md").read_text()


def test_bare_chat_refs_mean_ollama(project):
    add_to_rai_toml(project, '[models]\nreading = "qwen3:8b"\n')
    loaded = load_project(project.root)
    assert loaded.models.reading == "qwen3:8b"
    assert parse_ref(loaded.models.reading).provider == "ollama"


def test_a_bare_embedding_ref_is_an_ollama_model(project):
    add_to_rai_toml(project, '[models]\nembedding = "qwen3-embedding:0.6b"\n')
    assert load_project(project.root).models.embedding == ("qwen3-embedding:0.6b")


def test_an_all_opencode_project_needs_no_provider_blocks(project):
    add_to_rai_toml(
        project,
        '[models]\nreading = "opencode-go/reader"\n'
        'summarising = "opencode-go/summary"\n'
        'embedding = "ollama/embedding"\n'
        '[agents]\npeer = "opencode-go/research"\n'
        'critic = "opencode-go/sparring"\n',
    )
    assert cli(project, "sync").exit_code == 0
    config = jsonc.load(project.root / "opencode.jsonc")
    assert "providers" not in config
    assert config["model"] == "opencode-go/research"


def test_a_fresh_project_is_in_sync(project):
    result = cli(project, "sync", "--check")
    assert result.exit_code == 0, result.output
    assert "up to date" in result.output


def test_changing_settings_then_syncing_updates_every_generated_value(project):
    add_to_rai_toml(
        project,
        '[models]\nreading = "opencode-go/reader-model"\n'
        'summarising = "opencode-go/summary-model"\n'
        'embedding = "ollama/embed-model"\n'
        '[agents]\npeer = "opencode-go/research-model"\n'
        'critic = "opencode-go/sparring-model"\n'
        '[opencode]\nrai_command = ["rai"]\n',
    )
    check = cli(project, "sync", "--check")
    assert check.exit_code == 1 and "opencode.jsonc" in check.output
    assert cli(project, "sync").exit_code == 0
    assert cli(project, "sync", "--check").exit_code == 0

    config = jsonc.load(project.root / "opencode.jsonc")
    assert config["model"] == "opencode-go/research-model"
    assert "providers" not in config
    assert config["mcp"]["servers"]["rai"]["command"] == [
        "rai", "--project", ".", "serve",
    ]  # fmt: skip
    agents = project.root / ".opencode" / "agents"
    assert 'model: "opencode-go/research-model"' in (agents / "peer.md").read_text()
    assert 'model: "opencode-go/sparring-model"' in (agents / "critic.md").read_text()
    assert "RAI='rai'" in (project.root / ".githooks" / "post-commit").read_text()
    # only the model line of an agent changes; its instructions stay as they were
    assert "You are the Peer" in (agents / "peer.md").read_text()


def test_sync_normalises_leading_dot_slash_in_drafts_dir(project):
    toml = project.root / "rai.toml"
    toml.write_text(
        toml.read_text().replace('dir = "drafts"', 'dir = "./chapters/"', 1)
    )
    assert cli(project, "sync").exit_code == 0
    hook = (project.root / ".githooks" / "post-commit").read_text()
    assert "DRAFTS='chapters/'" in hook


def test_hand_edited_generated_files_are_not_overwritten(project):
    path = project.root / "opencode.jsonc"
    path.write_text(path.read_text() + "// my own note\n")
    add_to_rai_toml(project, '[agents]\npeer = "opencode-go/other-model"\n')
    result = cli(project, "sync")
    assert result.exit_code == 1 and "edited by hand" in result.output
    assert "my own note" in path.read_text()
    assert "other-model" not in path.read_text()
    assert "other-model" in (project.root / "opencode.jsonc.rai-new").read_text()
    forced = cli(project, "sync", "--force")
    assert forced.exit_code == 0
    assert "other-model" in path.read_text()
    assert not (project.root / "opencode.jsonc.rai-new").exists()


def test_config_command_shows_values_and_sources(project):
    add_to_rai_toml(project, '[models]\nsummarising = "opencode-go/mine"\n')
    out = cli(project, "config").output
    assert "[models] summarising = 'opencode-go/mine'   <- rai.toml" in out
    assert f"[models] reading = {project.models.reading!r}   <- built-in default" in out
    assert f"[agents] peer = {project.agents.peer!r}   <- built-in default" in out
    assert "[opencode] rai_command = []   <- built-in default" in out
    assert f"Embeddings use Ollama ({project.models.embedding})" in out
    assert "OpenCode reaches it" not in out


# doctor ---------------------------------------------------------------------
def test_doctor_lists_what_the_server_has_when_a_name_is_missing(
    project, monkeypatch, fake_http
):
    fake_http["/api/tags"] = {
        "models": [{"name": "qwen3.6:27b"}, {"name": "gemma4:31b"}]
    }
    monkeypatch.setenv("OLLAMA_HOST", "127.0.0.1:11434")
    out = cli(project, "doctor").output
    assert "FIX  embedding model ollama/qwen3-embedding:0.6b" in out
    assert "the server has: gemma4:31b, qwen3.6:27b" in out
    assert "rai ignores it" in out


def test_doctor_reports_a_missing_opencode_key_once(project, fake_http):
    out = cli(project, "doctor").output
    assert out.count("OpenCode Go key set") == 1
    assert "OpenCode Go model list" not in out


def test_doctor_reports_a_missing_commandcode_key_once(project, fake_http):
    add_to_rai_toml(
        project, '[models]\nreading = "commandcode/deepseek/deepseek-v4.1-flash"\n'
    )
    out = cli(project, "doctor").output
    assert out.count("Command Code key set") == 1
    assert "COMMANDCODE_API_KEY or CMD_API_KEY" in out
    assert "Command Code model list" not in out


def test_doctor_only_lists_commandcode_chat_models(project, monkeypatch, fake_http):
    fake_http["/api/tags"] = {"models": [{"name": "qwen3-embedding:0.6b"}]}
    fake_http["https://api.commandcode.ai/provider/v1/models"] = {
        "data": [
            {
                "id": "deepseek/deepseek-v4.1-flash",
                "supported_endpoints": ["/chat/completions", "/messages"],
            },
            {"id": "claude-sonnet-4-6", "supported_endpoints": ["/messages"]},
        ]
    }
    add_to_rai_toml(
        project,
        "[models]\n"
        'reading = "commandcode/deepseek/deepseek-v4.1-flash"\n'
        'summarising = "commandcode/claude-sonnet-4-6"\n',
    )
    monkeypatch.setenv("COMMANDCODE_API_KEY", "test-key")
    out = cli(project, "doctor").output
    assert "ok   reading model commandcode/deepseek/deepseek-v4.1-flash" in out
    assert "FIX  summarising model commandcode/claude-sonnet-4-6" in out
    assert "/chat/completions" in out


def test_doctor_accepts_an_ollama_model_named_without_its_latest_tag(
    project, fake_http
):
    add_to_rai_toml(project, '[models]\nreading = "ollama/llama3"\n')
    fake_http["/api/tags"] = {
        "models": [
            {"name": "llama3:latest"},
            {"name": "qwen3-embedding:0.6b"},
        ]
    }
    assert "ok   reading model ollama/llama3" in cli(project, "doctor").output


def test_doctor_flags_project_files_that_lag_the_settings(
    project, monkeypatch, fake_http
):
    fake_http["/api/tags"] = {"models": [{"name": "qwen3-embedding:0.6b"}]}
    fake_http["/v1/models"] = {"data": [{"id": "test-chat"}, {"id": "qwen3.6:27b"}]}
    monkeypatch.setenv("OPENCODE_API_KEY", "test-key")
    add_to_rai_toml(
        project,
        '[models]\nreading = "opencode-go/qwen3.6:27b"\n'
        '[agents]\npeer = "opencode-go/qwen3.6:27b"\n',
    )
    out = cli(project, "doctor").output
    assert "ok   reading model opencode-go/qwen3.6:27b" in out
    assert "FIX  opencode.jsonc, agent models and git hook match the settings" in out
    assert "run `rai sync`" in out


def test_doctor_checks_every_go_stage_and_the_embedding(
    project, monkeypatch, fake_http
):
    fake_http["/api/tags"] = {"models": [{"name": "embedding"}]}
    fake_http["/v1/models"] = {
        "data": [
            {"id": "reader"},
            {"id": "summary"},
            {"id": "research"},
            {"id": "sparring"},
        ]
    }
    add_to_rai_toml(
        project,
        '[models]\nreading = "opencode-go/reader"\n'
        'summarising = "opencode-go/summary"\n'
        'embedding = "ollama/embedding"\n'
        '[agents]\npeer = "opencode-go/research"\n'
        'critic = "opencode-go/sparring"\n',
    )
    assert cli(project, "sync").exit_code == 0
    monkeypatch.setenv("OPENCODE_API_KEY", "test-key")
    out = cli(project, "doctor").output
    assert "ok   OpenCode Go key set" in out
    assert "ok   reading model opencode-go/reader" in out
    assert "ok   embedding model ollama/embedding" in out


def test_doctor_distinguishes_go_from_console_models(project, monkeypatch, fake_http):
    fake_http["/api/tags"] = {"models": [{"name": "embedding"}]}
    fake_http["https://opencode.ai/inference/go/v1/models"] = {
        "data": [{"id": "go-reader"}]
    }
    fake_http["https://opencode.ai/inference/v1/models"] = {
        "data": [{"id": "console-summary"}]
    }
    add_to_rai_toml(
        project,
        '[models]\nreading = "opencode-go/go-reader"\n'
        'summarising = "opencode/console-summary"\n'
        'embedding = "ollama/embedding"\n',
    )
    assert cli(project, "sync").exit_code == 0
    monkeypatch.setenv("OPENCODE_API_KEY", "test-key")
    out = cli(project, "doctor").output
    assert "ok   OpenCode Go key set" in out
    assert "ok   OpenCode Console key set" in out
    assert "ok   reading model opencode-go/go-reader" in out
    assert "ok   summarising model opencode/console-summary" in out


def test_doctor_validates_the_configured_docling_device(
    project, monkeypatch, fake_http
):
    fake_http["/api/tags"] = {"models": [{"name": "qwen3-embedding:0.6b"}]}
    monkeypatch.setenv("DOCLING_DEVICE", "rocm")
    out = cli(project, "doctor").output
    assert "FIX  Docling device rocm" in out
    assert "DOCLING_DEVICE" in out


def test_doctor_flags_a_missing_go_chat_model(project, monkeypatch, fake_http):
    fake_http["/api/tags"] = {"models": [{"name": "qwen3-embedding:0.6b"}]}
    fake_http["/v1/models"] = {"data": [{"id": "test-chat"}]}
    add_to_rai_toml(project, '[models]\nreading = "opencode-go/missing"\n')
    monkeypatch.setenv("OPENCODE_API_KEY", "test-key")
    out = cli(project, "doctor").output
    assert "FIX  reading model opencode-go/missing" in out
    assert "check the model ID" in out


def test_doctor_checks_agent_models_against_opencodes_catalogue(
    project, monkeypatch, fake_http
):
    fake_http["/api/tags"] = {"models": [{"name": "qwen3-embedding:0.6b"}]}
    fake_http["/v1/models"] = {"data": [{"id": "test-chat"}]}
    monkeypatch.setenv("OPENCODE_API_KEY", "test-key")
    monkeypatch.setattr("rai.cli._opencode_info", lambda: (True, 2, "2.3.2"))
    monkeypatch.setattr(
        "rai.opencode_sessions.available_models",
        lambda p: {"opencode-go/test-chat"},
    )
    out = cli(project, "doctor").output
    assert "ok   peer model opencode-go/test-chat" in out
    assert "ok   critic model opencode-go/test-chat" in out


def test_doctor_flags_an_agent_model_opencode_cannot_reach(
    project, monkeypatch, fake_http
):
    fake_http["/api/tags"] = {"models": [{"name": "qwen3-embedding:0.6b"}]}
    fake_http["/v1/models"] = {"data": [{"id": "test-chat"}]}
    monkeypatch.setenv("OPENCODE_API_KEY", "test-key")
    monkeypatch.setattr("rai.cli._opencode_info", lambda: (True, 2, "2.3.2"))
    monkeypatch.setattr(
        "rai.opencode_sessions.available_models",
        lambda p: {"opencode-go/test-chat"},
    )
    add_to_rai_toml(project, '[agents]\npeer = "opencode-go/missing"\n')
    out = cli(project, "doctor").output
    assert "FIX  peer model opencode-go/missing" in out
    assert "connect that provider in OpenCode" in out


def test_third_party_agent_refs_render_through_sync(project):
    add_to_rai_toml(
        project,
        '[agents]\npeer = "openrouter/anthropic/claude-sonnet-5.5#high"\n',
    )
    assert cli(project, "sync").exit_code == 0
    config = jsonc.load(project.root / "opencode.jsonc")
    assert config["model"] == "openrouter/anthropic/claude-sonnet-5.5"
    peer = (project.root / ".opencode" / "agents" / "peer.md").read_text()
    assert 'model: "openrouter/anthropic/claude-sonnet-5.5#high"' in peer


@pytest.mark.parametrize("stage", ["research", "sparring"])
def test_removed_agent_stages_are_rejected(tmp_path, stage):
    root = tmp_path / "p"
    root.mkdir()
    (root / "rai.toml").write_text(f'[models]\n{stage} = "opencode-go/x"\n')
    with pytest.raises(ConfigError, match=f"unknown setting \\[models\\] {stage}"):
        load_project(root)


def test_doctor_outside_a_project_uses_the_builtin_defaults(
    tmp_path, monkeypatch, fake_http
):
    fake_http["/api/tags"] = {"models": [{"name": "qwen3-embedding:0.6b"}]}
    monkeypatch.chdir(tmp_path)
    out = runner.invoke(app, ["doctor"]).output
    assert "Using rai's built-in defaults" in out
    assert "project's .env" not in out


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
        line
        for line in path.read_text().splitlines()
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


def test_jsonc_strips_trailing_commas_without_touching_strings():
    raw = """
    {
      "bracket": ",]",
      "spaced_brace": ", }",
      "inner": "a, ] b",
      "comment_like": "// ,}",
      "block_comment_like": "/* ,] */",
      "escaped": "quote \\",}",
      "trailing_backslash": ["x\\\\", ],
      "items": [
        1,
        2, // trailing comment before close
      ],
      "nested": {
        "a": true, /* block comment before close */
      },
    }
    """
    assert jsonc.loads(raw) == {
        "bracket": ",]",
        "spaced_brace": ", }",
        "inner": "a, ] b",
        "comment_like": "// ,}",
        "block_comment_like": "/* ,] */",
        "escaped": 'quote ",}',
        "trailing_backslash": ["x\\"],
        "items": [1, 2],
        "nested": {"a": True},
    }
