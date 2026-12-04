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
    for stage in ("reading", "summarising", "research", "sparring", "embedding"):
        assert f"# {stage} =" in text


def test_project_template_lists_every_optional_setting():
    text = (TEMPLATE_DIR / "rai.toml").read_text()
    for settings in (
        ZoteroSettings,
        ModelSettings,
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
    for section in ("zotero", "models", "ollama", "opencode", "scout", "limits"):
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
    assert {p.stem for p in COMMANDS.glob("*.md")} == {
        "check-claims",
        "remember",
        "tend",
        "wrap",
    }
    for path in COMMANDS.glob("*.md"):
        agent = frontmatter(path).get("agent")
        assert agent is None or agent in agents


def test_provenance_and_reading_rules_are_in_the_templates():
    agents = (TEMPLATE_DIR / "AGENTS.md").read_text()
    assert "Reading status belongs to the writer only" in agents
    assert "Provenance and epistemic boundaries" in agents
    assert "prior assessments, not memory" in agents
    peer = flat((AGENTS / "peer.md").read_text())
    assert "never call `set_reading_status` for your own reading" in peer
    assert "prior assessments, not memory" in peer
    critic = flat((AGENTS / "critic.md").read_text())
    assert "prior assessments, not memory" in critic


def test_working_note_permissions_split_by_agent():
    def allows(agent: str, action: str) -> bool:
        return any(
            rule["action"] == action and rule["effect"] == "allow"
            for rule in frontmatter(AGENTS / f"{agent}.md")["permissions"]
        )

    writes = (
        "rai_save_note",
        "rai_save_notes",
        "rai_revise_note",
        "rai_set_note_status",
        "rai_tend_memory",
    )
    reads = ("rai_read_notes", "rai_read_note", "rai_search_notes")
    for action in writes + reads:
        assert allows("peer", action), f"peer cannot {action}"
    for action in reads:
        assert allows("critic", action), f"critic cannot {action}"
    for action in writes:
        assert not allows("critic", action), f"critic can {action}"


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


def test_pytorch_comes_from_the_cpu_only_index():
    import tomllib

    from rai.config import HARNESS_ROOT

    data = tomllib.loads((HARNESS_ROOT / "pyproject.toml").read_text())
    indexes = {i["name"]: i for i in data["tool"]["uv"]["index"]}
    assert indexes["pytorch-cpu"]["url"].endswith("/whl/cpu")
    assert indexes["pytorch-cpu"]["explicit"] is True
    for package in ("torch", "torchvision"):
        assert data["tool"]["uv"]["sources"][package][0]["index"] == "pytorch-cpu"
        assert any(d.startswith(package) for d in data["project"]["dependencies"])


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


def test_wrap_asks_for_the_three_parts_and_both_primary_agents_can_record_them():
    wrap = (COMMANDS / "wrap.md").read_text()
    for part in ("wrap_session", "discussed", "understandings", "left_off"):
        assert part in wrap, part
    for name in ("peer", "critic"):
        allowed = {
            r["action"]
            for r in frontmatter(AGENTS / f"{name}.md")["permissions"]
            if r["effect"] == "allow"
        }
        assert "rai_wrap_session" in allowed, name


def test_remember_and_wrap_return_note_writing_to_the_conversational_agent():
    remember = COMMANDS / "remember.md"
    assert frontmatter(remember)["agent"] == "peer"
    text = remember.read_text()
    for needed in (
        "search_notes",
        "save_notes",
        "revise_note",
        'author="writer"',
        "writer_utterance",
        "(yours)",
        "(mine)",
    ):
        assert needed in text, needed
    allowed = {
        r["action"]
        for r in frontmatter(AGENTS / "peer.md")["permissions"]
        if r["effect"] == "allow"
    }
    assert {"rai_search_notes", "rai_save_notes", "rai_revise_note"} <= allowed

    wrap = (COMMANDS / "wrap.md").read_text()
    assert "keep, edit or skip" in wrap and "at most three" in wrap
    assert "Do NOT create" not in wrap and "/remember" in wrap
    peer = flat((AGENTS / "peer.md").read_text())
    # The two no longer disagree about creating notes at /wrap.
    assert "during `/wrap`" not in peer
    assert "keeps a proposal at the end of `/wrap`" in peer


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
        "save_note",
        "save_notes",
        "revise_note",
        "set_note_status",
        "wrap_session",
        "tend_memory",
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
        "wrap_session",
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


def test_the_critic_may_wrap_but_not_write_other_notes():
    critic = flat((AGENTS / "critic.md").read_text())
    allowed = {
        r["action"]
        for r in frontmatter(AGENTS / "critic.md")["permissions"]
        if r["effect"] == "allow"
    }
    assert "rai_wrap_session" in allowed
    assert not allowed & {"rai_save_note", "rai_save_notes", "rai_revise_note"}
    assert "the only working note you may create" in critic
    assert "never create or revise them" in critic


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
