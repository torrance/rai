"""The project template's agents, commands and config agree with the code."""

import re
import tomllib
from dataclasses import asdict, fields
from pathlib import Path

import anyio
import yaml

from rai import jsonc
from rai.config import (
    TEMPLATE_DIR,
    AgentSettings,
    Limits,
    ModelSettings,
    OllamaSettings,
    OpenCodeSettings,
    Project,
    ScoutSettings,
    ZoteroSettings,
)
from rai.server import make_server

AGENTS = TEMPLATE_DIR / ".opencode" / "agents"
COMMANDS = TEMPLATE_DIR / ".opencode" / "commands"


def flat(text):
    """Text with line wrapping ignored, for checking what the prose says."""
    return " ".join(text.split())


def frontmatter(path):
    match = re.match(r"^---\n(.*?)\n---\n", path.read_text(), re.DOTALL)
    assert match, f"{path.name} has no frontmatter"
    return yaml.safe_load(match.group(1))


def test_jsonc_handles_urls_comments_and_trailing_commas():
    data = jsonc.loads('{"a": "https://x.org//y", // note\n "b": [1, 2,],}')
    assert data == {"a": "https://x.org//y", "b": [1, 2]}


def test_project_template_shows_commented_stage_model_defaults():
    text = (TEMPLATE_DIR / "rai.toml").read_text()
    assert "[models] chat" not in text
    assert "Scout" not in text
    assert "# [models]" in text
    for stage in ("reading", "summarising", "embedding"):
        assert f"# {stage} =" in text
    assert "# [agents]" in text
    for agent in ("peer", "critic"):
        assert f"# {agent} =" in text


def test_project_template_lists_every_optional_setting():
    text = (TEMPLATE_DIR / "rai.toml").read_text()
    for settings in (
        ZoteroSettings,
        ModelSettings,
        AgentSettings,
        OllamaSettings,
        OpenCodeSettings,
        ScoutSettings,
        Limits,
    ):
        for setting in fields(settings):
            assert setting.name in text, setting.name


def test_project_template_commented_defaults_match_the_code():
    text = (TEMPLATE_DIR / "rai.toml").read_text()
    text = (
        text.replace("{{PROJECT_NAME}}", "p")
        .replace("{{PROJECT_TITLE}}", "")
        .replace("{{COLLECTION}}", "")
        .replace("{{TAGS}}", "[]")
    )
    text = re.sub(r"^# (\[[^\]]+\]|[a-z_]+ = .*)$", r"\1", text, flags=re.MULTILINE)
    data = tomllib.loads(text)
    defaults = Project(root=Path("."))
    for section in (
        "zotero",
        "models",
        "agents",
        "ollama",
        "opencode",
        "scout",
        "limits",
    ):
        assert data[section] == asdict(getattr(defaults, section)), section
    assert data["drafts"] == {"dir": defaults.drafts_dir_name}
    assert data["project"] == {"name": "p", "title": ""}


def test_rendered_config_parses_and_names_servers(project):
    config = jsonc.load(project.root / "opencode.jsonc")
    assert set(config["mcp"]["servers"]) == {"rai", "zotero", "papers"}
    assert config["instructions"] == [".rai/brief.md"]
    assert "providers" not in config


def test_the_project_template_has_no_local_chat_settings():
    text = (TEMPLATE_DIR / "rai.toml").read_text()
    for word in (
        "num_ctx",
        "opencode_base_url",
        "quick_variant",
        "provider_package",
    ):
        assert word not in text


def test_template_says_not_to_read_the_reading_list_directly():
    for path in (
        TEMPLATE_DIR / "AGENTS.md",
        AGENTS / "peer.md",
        AGENTS / "critic.md",
    ):
        text = flat(path.read_text()).lower()
        assert "do not read `reports/reading-list.md` directly" in text, path
        assert 'candidate="c9"' in text, path


def test_every_rai_tool_named_in_permissions_exists(project):
    tools = {t.name for t in anyio.run(make_server(project).list_tools)}
    for path in AGENTS.glob("*.md"):
        for rule in frontmatter(path)["permissions"]:
            action = rule["action"]
            if action.startswith("rai_"):
                assert action[4:] in tools, f"{path.name}: no tool {action}"


def test_every_agent_denies_drafts_last_and_never_allows_them():
    for path in AGENTS.glob("*.md"):
        rules = frontmatter(path)["permissions"]
        edits = [r for r in rules if r["action"] == "edit"]
        assert edits[-1] == {
            "action": "edit",
            "resource": "drafts/**",
            "effect": "deny",
        }
        for rule in edits:
            if rule["effect"] in {"allow", "ask"}:
                assert not rule["resource"].startswith(("drafts", "*", "**"))


def test_commands_point_at_existing_agents():
    agents = {p.stem for p in AGENTS.glob("*.md")}
    assert {p.stem for p in COMMANDS.glob("*.md")} == {"check-claims"}
    for path in COMMANDS.glob("*.md"):
        agent = frontmatter(path).get("agent")
        assert agent is None or agent in agents


def test_provenance_and_reading_rules_are_in_the_templates():
    agents = flat((TEMPLATE_DIR / "AGENTS.md").read_text())
    assert "Reading status belongs to the writer only" in agents
    assert "Provenance and epistemic boundaries" in agents
    assert "prior assessments" in agents
    assert "Maps are a model's reading, never the writer's knowledge." in agents
    assert "Say it like this when you speak to the writer about a map." in agents
    assert "Every report you write starts with an author block" in agents
    assert 'Follow the block with one line, "How this was made' in agents
    assert "Maps point, sources prove, and a map is never the writer's own." in agents
    peer = flat((AGENTS / "peer.md").read_text())
    assert 'Follow "Provenance and epistemic boundaries"' in peer
    assert "Maps (the corpus map, the manuscript map, chapter notes)" in peer
    assert "Write the assessment fields" in peer
    assert (
        "Every report in `reports/research/` or `reports/plans/` starts "
        "with the author block"
    ) in peer
    assert 'and a "How this was made" line' in peer
    assert "Working map (Peer): the groups I propose" in peer
    critic = flat((AGENTS / "critic.md").read_text())
    assert 'Follow "Provenance and epistemic boundaries"' in critic
    assert "a model's assessment of the library, not the writer's position" in critic
    assert "Every feedback file starts with the author block" in critic
    assert "Written by Critic (AI critic agent)" in critic
    assert "Write the assessment fields" in critic


def test_shipped_templates_have_no_project_specific_map_names():
    for path in TEMPLATE_DIR.rglob("*.md"):
        text = path.read_text()
        for banned in ("Q7", "Ostrom", "16 families"):
            assert banned not in text, (path.relative_to(TEMPLATE_DIR), banned)


def test_no_subagent_is_enabled(project):
    assert not (AGENTS / "reader.md").exists()
    config = jsonc.load(project.root / "opencode.jsonc")
    assert {"action": "subagent", "resource": "*", "effect": "deny"} in config[
        "permissions"
    ]
    for path in AGENTS.glob("*.md"):
        assert frontmatter(path)["mode"] == "primary"
        for rule in frontmatter(path)["permissions"]:
            assert rule["action"] != "subagent"


def test_no_agent_allows_every_zotero_tool():
    for path in AGENTS.glob("*.md"):
        for rule in frontmatter(path)["permissions"]:
            if rule["effect"] == "allow":
                assert rule["action"] != "zotero_*", f"{path.name} allows Zotero writes"


def test_pytorch_backends_are_uv_dependency_groups():
    import tomllib

    from rai.config import HARNESS_ROOT

    data = tomllib.loads((HARNESS_ROOT / "pyproject.toml").read_text())
    groups = data["dependency-groups"]
    rocm_devices = {
        "rocm-gfx10": {
            "gfx1010",
            "gfx1011",
            "gfx1012",
            "gfx1030",
            "gfx1031",
            "gfx1032",
            "gfx1033",
            "gfx1034",
            "gfx1035",
            "gfx1036",
        },
        "rocm-gfx11": {
            "gfx1100",
            "gfx1101",
            "gfx1102",
            "gfx1103",
            "gfx1150",
            "gfx1151",
            "gfx1152",
            "gfx1153",
        },
        "rocm-gfx12": {"gfx1200", "gfx1201", "gfx1250"},
        "rocm-gfx9": {"gfx908", "gfx90a", "gfx942", "gfx950"},
    }

    def declares(deps, package):
        return any(
            re.match(rf"^{re.escape(package)}(?:[<>=!~\[ ]|$)", dep) for dep in deps
        )

    for backend in ("cpu", "cuda", *rocm_devices):
        assert declares(groups[backend], "torch"), backend
        assert declares(groups[backend], "torchvision"), backend
    assert "rocm" not in groups
    for group, devices in rocm_devices.items():
        for package in ("rocm", "rocm-sdk-core", "rocm-sdk-libraries", "triton-rocm"):
            assert declares(groups[group], package), (group, package)
        for device in devices:
            assert declares(groups[group], f"rocm-sdk-device-{device}"), (
                group,
                device,
            )
    declared_devices = [
        dep.split("==", 1)[0].removeprefix("rocm-sdk-device-")
        for group in rocm_devices
        for dep in groups[group]
        if dep.startswith("rocm-sdk-device-")
    ]
    assert sorted(declared_devices) == sorted(set().union(*rocm_devices.values()))
    assert not any(
        declares(data["project"]["dependencies"], package)
        for package in ("torch", "torchvision")
    )

    indexes = {i["name"]: i for i in data["tool"]["uv"]["index"]}
    for name, suffix in (
        ("pytorch-cpu", "/whl/cpu"),
        ("pytorch-cu132", "/whl/cu132"),
        ("pytorch-rocm", "/whl/rocm7.14"),
    ):
        assert indexes[name]["url"].endswith(suffix), name
        assert indexes[name]["explicit"] is True, name

    sources = data["tool"]["uv"]["sources"]
    for package in ("torch", "torchvision"):
        by_group = {source["group"]: source["index"] for source in sources[package]}
        assert by_group == {
            "cpu": "pytorch-cpu",
            "cuda": "pytorch-cu132",
            **{group: "pytorch-rocm" for group in rocm_devices},
        }, package
    for package in ("rocm", "rocm-sdk-core", "rocm-sdk-libraries", "triton-rocm"):
        assert sources[package][0]["index"] == "pytorch-rocm", package
    for devices in rocm_devices.values():
        for device in devices:
            package = f"rocm-sdk-device-{device}"
            assert sources[package][0]["index"] == "pytorch-rocm", package

    assert data["tool"]["uv"]["default-groups"] == ["dev", "cpu"]
    assert data["tool"]["uv"]["conflicts"] == [
        [
            {"group": "cpu"},
            {"group": "cuda"},
            {"group": "rocm-gfx10"},
            {"group": "rocm-gfx11"},
            {"group": "rocm-gfx12"},
            {"group": "rocm-gfx9"},
        ]
    ]
    assert "index-strategy" not in data["tool"]["uv"]
    assert data["tool"]["uv"]["override-dependencies"] == [
        "rocm[libraries] ; sys_platform == 'linux'"
    ]


def test_model_cache_lives_in_the_harness(monkeypatch):
    from rai.config import HARNESS_ROOT, MODEL_CACHE, load_env

    monkeypatch.delenv("HF_HOME", raising=False)
    load_env()
    import os

    assert os.environ["HF_HOME"] == str(MODEL_CACHE)
    assert MODEL_CACHE.is_relative_to(HARNESS_ROOT)


WRITES = {
    "peer": {
        ("reports/plans/**", "allow"),
        ("reports/research/**", "allow"),
        ("project.md", "ask"),
    },
    "critic": {("reports/feedback/**", "allow")},
}


def test_each_agent_can_write_only_where_intended():
    assert {p.stem for p in AGENTS.glob("*.md")} == set(WRITES)
    for path in AGENTS.glob("*.md"):
        rules = {
            (r["resource"], r["effect"])
            for r in frontmatter(path)["permissions"]
            if r["action"] == "edit" and r["effect"] != "deny"
        }
        assert rules == WRITES[path.stem], path.name


def test_the_template_has_no_references_to_the_old_layout():
    banned = (
        r"notes/",
        r"\bjournal\b",
        r"my_reading",
        r"my_status",
        r"themes\.yaml",
        r"reading-queue",
        r"research/readings",
    )
    for path in TEMPLATE_DIR.rglob("*"):
        if path.is_file():
            text = path.read_text()
            for pattern in banned:
                assert not re.search(pattern, text), f"{path.name}: {pattern}"


def test_global_permissions_deny_code_mode_and_the_shell(project):
    rules = jsonc.load(project.root / "opencode.jsonc")["permissions"]
    denied = {
        r["action"] for r in rules if r["effect"] == "deny" and r["resource"] == "*"
    }
    assert {
        "edit",
        "shell",
        "execute",
        "webfetch",
        "subagent",
        "external_directory",
    } <= denied


def test_every_server_tool_is_given_to_at_least_one_agent(project):
    tools = {t.name for t in anyio.run(make_server(project).list_tools)}
    granted = {
        r["action"][4:]
        for path in AGENTS.glob("*.md")
        for r in frontmatter(path)["permissions"]
        if r["action"].startswith("rai_") and r["effect"] == "allow"
    }
    assert tools - granted == set(), f"no agent can use: {sorted(tools - granted)}"
    assert granted - tools == set(), (
        f"agents are granted tools that don't exist: {sorted(granted - tools)}"
    )


def test_there_are_two_primary_agents_peer_and_critic():
    assert {p.stem for p in AGENTS.glob("*.md")} == {"peer", "critic"}
    config = (TEMPLATE_DIR / "opencode.jsonc").read_text()
    assert '"default_agent": "peer"' in config


def test_outside_search_and_deep_read_go_to_peer_and_critic():
    for name in ("peer", "critic"):
        allowed = {
            r["action"]
            for r in frontmatter(AGENTS / f"{name}.md")["permissions"]
            if r["effect"] == "allow"
        }
        assert {
            "websearch",
            "papers_search_papers",
            "rai_deep_read",
            "rai_read_candidate",
            "rai_save_candidate",
        } <= allowed, name


def test_peer_is_told_to_search_outside_only_when_asked():
    text = flat((AGENTS / "peer.md").read_text())
    assert "## Stay in the library unless asked" in text
    assert "only when the writer asks you to" in text
    assert "Never go looking on your own initiative" in text
    assert "Offer works in chat" in text
    assert "record nothing" in text


def test_writes_need_a_request_or_explicit_approval():
    agents = flat((TEMPLATE_DIR / "AGENTS.md").read_text())
    assert "## Before you write" in agents
    assert "An explicit request" in agents
    assert "plainly stated in chat" in agents
    assert "a search request is not permission to add candidates" in agents
    assert "a research question is not permission to write a report" in agents
    peer = flat((AGENTS / "peer.md").read_text())
    assert "When the writer answers" in peer
    assert "record nothing" in peer
    assert "only when the writer explicitly asks or agrees to your" in peer
    critic = flat((AGENTS / "critic.md").read_text())
    assert "ask whether to add it to the reading list" in critic
    assert "write it only when the writer asks or agrees" in critic


RECORDING_TOOLS = {
    "peer": [
        "update_claim",
        "resolve_objection",
        "record_decision",
        "revoke_decision",
        "set_reading_status",
        "save_candidate",
        "save_candidates",
        "decide_candidate",
        "judge_library_match",
    ],
    "critic": [
        "raise_objections",
        "resolve_objection",
        "record_decision",
        "revoke_decision",
        "set_reading_status",
        "save_candidate",
        "save_candidates",
        "decide_candidate",
        "judge_library_match",
    ],
}


def test_each_agent_is_told_about_every_recording_tool_it_may_use():
    for name, tools in RECORDING_TOOLS.items():
        text = (AGENTS / f"{name}.md").read_text()
        allowed = {
            r["action"]
            for r in frontmatter(AGENTS / f"{name}.md")["permissions"]
            if r["effect"] == "allow"
        }
        for tool in tools:
            assert f"rai_{tool}" in allowed, f"{name} cannot call {tool}"
            assert f"`{tool}`" in text or f"`{tool}(" in text, f"{name} not told {tool}"
        assert f'agent="{name}"' in text and "writer_utterance" in text


def test_agent_prompts_do_not_leak_implementation_vocabulary():
    texts = [(TEMPLATE_DIR / "AGENTS.md").read_text()]
    texts += [p.read_text() for p in AGENTS.glob("*.md")]
    texts += [p.read_text() for p in COMMANDS.glob("*.md")]
    for text in texts:
        body = text.split("\n---\n", 1)[-1]
        for word in ("[models]", "ToolResult", "Plane 1", "Plane 2", "ContextCompiler"):
            assert word not in body, word


def test_agents_get_history_tools_and_memory_rules(project):
    for name in ("peer", "critic"):
        allowed = {
            r["action"]
            for r in frontmatter(AGENTS / f"{name}.md")["permissions"]
            if r["effect"] == "allow"
        }
        assert {
            "rai_list_sessions",
            "rai_search_history",
            "rai_read_history",
        } <= allowed, name
        assert not allowed & {
            "rai_wrap_session",
            "rai_tend_memory",
            "rai_save_note",
            "rai_search_notes",
        }, name
    agents = (TEMPLATE_DIR / "AGENTS.md").read_text()
    assert "Memory: what you can know about earlier conversations" in agents
    assert "What the history is, and what it is not" in agents
    assert "How to use what you found" in agents
    assert "When things disagree" in agents

    import hashlib
    import json

    from rai.render import sync_project

    retired = ".opencode/commands/tend.md"
    path = project.root / retired
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("retired command", encoding="utf-8")
    (project.state_dir / "sync.json").write_text(
        json.dumps(
            {
                "files": {
                    retired: {"sha": hashlib.sha256(b"retired command").hexdigest()}
                }
            }
        ),
        encoding="utf-8",
    )
    result = sync_project(project)
    assert retired in result.removed and not path.exists()

    path.write_text("edited by the writer", encoding="utf-8")
    (project.state_dir / "sync.json").write_text(
        json.dumps(
            {
                "files": {
                    retired: {"sha": hashlib.sha256(b"retired command").hexdigest()}
                }
            }
        ),
        encoding="utf-8",
    )
    result = sync_project(project)
    assert retired in result.retired_kept and path.exists()


def test_context_hygiene_section_is_present_bounded_and_pointed_to():
    agents = (TEMPLATE_DIR / "AGENTS.md").read_text()
    before = agents.index("## Before you write")
    hygiene = agents.index("## Context hygiene")
    provenance = agents.index("## Provenance and epistemic boundaries")
    assert before < hygiene < provenance
    section = agents[hygiene:provenance]
    assert len(section.split()) <= 180
    assert "resent on every later model call" in flat(section)
    critic = flat((AGENTS / "critic.md").read_text()).lower()
    assert "see context hygiene in the house rules" in critic
    peer = flat((AGENTS / "peer.md").read_text()).lower()
    assert "context hygiene in the house rules governs how much to load" in peer


def test_check_claims_body_has_the_bounded_unsupported_rule():
    body = (COMMANDS / "check-claims.md").read_text()
    assert frontmatter(COMMANDS / "check-claims.md")["agent"] == "peer"
    text = flat(body).lower()
    assert "first three pages" in text
    assert "`limit=10` with `offset` 0, 10 and 20" in text
    assert "a page with fewer than 10 hits" in text
    assert "leave the claim unchecked" in text
    assert "verify_quote" in text


def test_the_old_craft_guidance_is_back():
    peer = flat((AGENTS / "peer.md").read_text())
    for phrase in (
        "Citation counts favour older work",
        "which sources are not worth the writer's time",
        "These are seeds",
        "best first",
        "A status reports what the library says, not a verdict on the argument",
        "add to my shortlist",
        "the maybe pile",
        "don't show me this again",
    ):
        assert phrase in peer, phrase
    critic = flat((AGENTS / "critic.md").read_text())
    for phrase in (
        "Say when an objection is your own",
        "Remind the writer briefly of any that are `will_address`",
        "is `dismissed`",
        "is `answered`",
    ):
        assert phrase in critic, phrase
