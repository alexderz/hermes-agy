"""Static hygiene, attribution, and manifest checks. No network and no agy."""

from __future__ import annotations

import ast
import importlib.util
import re
import shutil
import subprocess
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[1]
_PRODUCT = (
    "__init__.py",
    "acp_client.py",
    "approval_policy.py",
    "errors.py",
    "event_projector.py",
    "history_seed.py",
    "mcp_attach.py",
    "model_catalog.py",
    "project_dirs.py",
    "prompt_blocks.py",
    "runtime.py",
    "scope_isolation.py",
    "session_config.py",
    "session_proc.py",
    "turn_accounting.py",
)
# Whole public tokens only. The bare handle is not listed, so a foreign-domain
# address that starts with that handle still matches the email scan.
_PUBLIC_TOKENS = (
    "https://github.com/alexderz/hermes-agy",
    "alexderz/hermes-agy",
    "maintainer: alexderz",
    "Alex Derzhi",
)
_DIRECTSDK_LINES = (
    "Copyright (c) 2026 soyelmismo",
    "Copyright (c) 2026 Alex Derzhi",
    "Derived from antigravity-subscription-directsdk (MIT)",
)
_SNAPSHOT_LINE = "Adapted from hermes-agent plugins/t3-provider/project_sync.py (MIT)."
_DISCLOSURE = "Disclosure \u2014"


def _join(*parts: str) -> str:
    return "".join(parts)


def _hosts() -> tuple[str, ...]:
    return (
        _join("sat", "urn"),
        _join("plu", "to"),
        _join("ti", "tan"),
        _join("sh", "oe"),
    )


def _leak_literals() -> tuple[str, ...]:
    hosts = _hosts()
    return (
        _join("DER", "-"),
        _join(".", "mesh"),
        _join(".", "home"),
        _join("@", hosts[0]),
        _join("vault", "-", "hermes"),
        _join("/var/lib/", "hermes"),
        _join("/home/", "alex"),
        _join("10", ".69."),
        _join("192", ".168."),
        _join("100", ".64."),
        *hosts,
    )


def _credential_names() -> tuple[str, ...]:
    return (
        _join("antigravity-", "oauth-token"),
        _join("jetski-", "standalone-", "oauth-token"),
        _join("Key", "chains"),
    )


def _forbidden_modules() -> tuple[str, ...]:
    return (
        _join("hermes_cli.", "providers"),
        _join("tools.", "approval_context"),
        _join("hermes_", "home_key"),
        _join("agent.", "error_classifier"),
        _join("docs.", "poc"),
        _join("plugins.", "t3"),
    )


def _strip_public(text: str) -> str:
    cleaned = text
    for token in _PUBLIC_TOKENS:
        cleaned = cleaned.replace(token, "")
    return cleaned


def _ticket_re() -> re.Pattern[str]:
    return re.compile(r"\b" + _join("DER", "-") + r"[0-9]")


def _host_re() -> re.Pattern[str]:
    body = "|".join(re.escape(host) for host in _hosts())
    return re.compile(r"\b(?:" + body + r")\b", re.IGNORECASE)


def _private_ip_re() -> re.Pattern[str]:
    octet = r"(?:25[0-5]|2[0-4][0-9]|1[0-9][0-9]|[1-9]?[0-9])"
    blocks = (
        _join("10", r"\.") + octet + r"\." + octet + r"\." + octet,
        _join("192", r"\.", "168", r"\.") + octet + r"\." + octet,
        _join("172", r"\.") + r"(?:1[6-9]|2[0-9]|3[01])\." + octet + r"\." + octet,
        _join("100", r"\.") + r"(?:6[4-9]|[7-9][0-9]|1[01][0-9]|12[0-7])\." + octet + r"\." + octet,
    )
    return re.compile(r"\b(?:" + "|".join(blocks) + r")\b")


def _email_re() -> re.Pattern[str]:
    at = "@"
    local = r"[A-Za-z0-9._%+\-]+"
    domain = r"[A-Za-z0-9.\-]+\.[A-Za-z]{2,}"
    return re.compile(local + at + domain)


def _noreply_suffix() -> str:
    return _join("@", "users.noreply.github.com")


def _leak_hits(text: str) -> list[str]:
    scanned = _strip_public(text)
    hits: list[str] = []
    ticket = _ticket_re().search(scanned)
    if ticket:
        hits.append(ticket.group(0))
    for literal in _leak_literals():
        if literal.lower() in scanned.lower():
            hits.append(literal)
    host = _host_re().search(scanned)
    if host:
        hits.append(host.group(0))
    ip = _private_ip_re().search(scanned)
    if ip:
        hits.append(ip.group(0))
    allow = _noreply_suffix().lower()
    for match in _email_re().finditer(text):
        address = match.group(0)
        if address.lower().endswith(allow):
            continue
        hits.append(address)
    return hits


def _repo_files() -> list[Path]:
    listed = subprocess.check_output(
        ["git", "ls-files", "-z", "--cached", "--others", "--exclude-standard"],
        cwd=_ROOT,
    )
    files: list[Path] = []
    for raw in listed.split(b"\0"):
        if not raw:
            continue
        path = _ROOT / raw.decode("utf-8")
        if path.is_file():
            files.append(path)
    return files


def _read(path: Path) -> str:
    return path.read_text(encoding="utf-8")


def _load_yaml(path: Path) -> dict:
    from ruamel.yaml import YAML

    reader = YAML(typ="safe")
    reader.version = (1, 1)
    with path.open(encoding="utf-8") as handle:
        data = reader.load(handle)
    if not isinstance(data, dict):
        raise AssertionError(f"{path.name} must be a mapping")
    return data


def _imported_modules(tree: ast.AST) -> list[str]:
    found: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            found.extend(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            found.append(node.module)
        elif isinstance(node, ast.Call) and node.args:
            func = node.func
            name = func.attr if isinstance(func, ast.Attribute) else getattr(func, "id", "")
            if name == "import_module" and isinstance(node.args[0], ast.Constant):
                if isinstance(node.args[0].value, str):
                    found.append(node.args[0].value)
    return found


def test_this_module_has_no_raw_leak_literals() -> None:
    source = _read(Path(__file__))
    for literal in _leak_literals() + _credential_names():
        assert literal not in source
    assert _join("alexderz", "@", "example.com") not in source


def test_public_names_are_allowed_and_joined_leaks_are_not() -> None:
    assert _leak_hits("Maintainer Alex Derzhi https://github.com/alexderz/hermes-agy") == []
    assert _leak_hits("maintainer: alexderz repo alexderz/hermes-agy") == []
    leaked = "see " + _hosts()[0]
    assert _leak_hits(leaked)


def test_handle_at_foreign_domain_is_a_leak() -> None:
    address = _join("alexderz", "@", "example.com")
    assert address in _leak_hits(address)
    assert address in _leak_hits("Maintainer Alex Derzhi " + address)


def test_tracked_tree_has_no_private_leaks() -> None:
    offenders: list[str] = []
    for path in _repo_files():
        try:
            text = _read(path)
        except UnicodeDecodeError:
            offenders.append(f"{path.relative_to(_ROOT)}: not utf-8 text")
            continue
        hits = _leak_hits(text)
        if hits:
            rel = path.relative_to(_ROOT)
            offenders.append(f"{rel}: {hits}")
    assert offenders == []


def test_product_modules_do_not_reference_credentials_or_private_imports() -> None:
    forbidden = _forbidden_modules()
    credentials = _credential_names()
    for name in _PRODUCT:
        source = _read(_ROOT / name)
        for credential in credentials:
            assert credential not in source, name
        tree = ast.parse(source)
        modules = _imported_modules(tree)
        for module in modules:
            assert module not in forbidden, (name, module)
            assert not module.startswith(_join("plugins.", "t3")), (name, module)
            assert not module.startswith(_join("docs.", "poc")), (name, module)
        for module in forbidden:
            assert module not in source, (name, module)


def test_adapted_modules_carry_mit_attribution() -> None:
    for name in ("errors.py", "session_proc.py"):
        text = _read(_ROOT / name)
        for line in _DIRECTSDK_LINES:
            assert line in text, name
    snapshot = _read(_ROOT / "project_dirs.py")
    assert _SNAPSHOT_LINE in snapshot


def test_license_and_project_metadata() -> None:
    license_text = _read(_ROOT / "LICENSE")
    assert "MIT License" in license_text
    assert "Copyright (c) 2026 Alex Derzhi" in license_text
    assert "Copyright (c) 2026 soyelmismo" in license_text
    assert "antigravity-subscription-directsdk" in license_text
    assert "NousResearch/hermes-agent" in license_text
    assert "project_sync" in license_text

    project = _read(_ROOT / "pyproject.toml")
    assert 'name = "hermes-agy"' in project
    assert 'version = "0.2.19"' in project
    assert 'license = "MIT"' in project
    assert 'requires-python = ">=3.11"' in project
    assert "dependencies = []" in project
    assert 'testpaths = ["tests"]' in project
    assert 'pythonpath = ["."]' in project


def test_plugin_yaml_matches_lld_and_validates() -> None:
    manifest = _load_yaml(_ROOT / "plugin.yaml")
    assert manifest["name"] == "hermes-agy"
    assert manifest["manifest_version"] == 2
    assert manifest["version"] == "0.2.19"
    assert manifest["kind"] == "standalone"
    assert manifest["description"] == (
        "Delegated Antigravity ACP provider. Antigravity stays the agent. "
        "Hermes hosts Hermes tools and approvals. Fork-only for v0.2.19 "
        "(upstream catalog PR held): requires alexderz/hermes-agent (>=0.23.4); "
        "stock upstream NousResearch/hermes-agent (including v0.23.6) lacks "
        "agent.delegated_runtime and agent.delegated_mcp_scope until upstream "
        "PRs #163847 and #163848 land."
    )
    assert manifest["author"] == "Alex Derzhi"
    assert manifest["license"] == "MIT"
    assert manifest["homepage"] == "https://github.com/alexderz/hermes-agy"
    assert manifest["platforms"] == ["linux", "macos"]
    assert manifest["requires_hermes"] == ">=0.23.4"
    assert manifest["external_dependencies"] == [{"command": "agy"}]
    assert manifest["capabilities"] == ["delegated_runtime"]
    assert "granted_capabilities" not in manifest
    assert "requires_env" not in manifest
    assert "auth_type" not in manifest

    from hermes_cli.plugin_validate import validate_plugin_dir

    report = validate_plugin_dir(_ROOT)
    private = [warning for warning in report.warnings if "private core" in warning]
    assert report.ok, report.to_dict()
    assert report.failures == []
    assert private == [], private


def test_catalog_entry_matches_plugin_and_schema(tmp_path: Path) -> None:
    plugin = _load_yaml(_ROOT / "plugin.yaml")
    entry = _load_yaml(_ROOT / "catalog-entry.yaml")
    assert entry["name"] == "hermes-agy"
    assert entry["name"] == plugin["name"]
    assert entry["repo"] == "https://github.com/alexderz/hermes-agy"
    assert re.fullmatch(r"[0-9a-f]{40}", entry["sha"])
    assert entry["maintainer"] == "alexderz"
    assert entry["tier"] == "community"
    assert entry["category"] == "models"
    assert entry["requires_hermes"] == ">=0.23.4"
    assert entry["requires_hermes"] == plugin["requires_hermes"]
    assert entry["docs_url"] == "https://github.com/alexderz/hermes-agy#readme"
    assert entry["version"] == "0.2.19"
    assert entry["version"] == plugin["version"]
    assert entry["readme"] is True
    assert entry["platforms"] == ["linux", "macos"]
    assert entry["platforms"] == plugin["platforms"]
    assert entry["capabilities"] == {
        "provides_tools": [],
        "provides_hooks": ["on_session_prompt", "on_session_prompt_settled"],
        "provides_middleware": [],
        "requires_env": [],
    }
    assert "auth_type" not in entry
    description = entry["description"]
    assert isinstance(description, str)
    lowered_desc = description.lower()
    assert "fork-only" in lowered_desc
    assert "catalog" in lowered_desc and "held" in lowered_desc
    assert "alexderz/hermes-agent" in description
    assert "stock upstream" in lowered_desc
    assert "v0.23.6" in description
    assert "agent.delegated_runtime" in description
    assert "agent.delegated_mcp_scope" in description
    assert _DISCLOSURE in description
    tail = description.split(_DISCLOSURE, 1)[1].lower()
    assert "official" in tail and "agy" in tail
    assert "oauth" in tail and "third-party" in tail
    assert "token" in tail and "keychain" in tail
    assert "stdio" in tail and "hermes-tools" in tail

    script = Path(importlib.import_module("hermes_cli").__file__).resolve().parents[1]
    script = script / "scripts" / "validate_plugin_catalog.py"
    spec = importlib.util.spec_from_file_location("validate_plugin_catalog", script)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    staged = tmp_path / f"{entry['name']}.yaml"
    shutil.copyfile(_ROOT / "catalog-entry.yaml", staged)
    errors, _warnings = module.validate_file(staged)
    assert errors == []
