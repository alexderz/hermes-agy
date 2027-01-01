"""Offline ``agy acp`` child and plugin doubles for G3 tests.

The child is a real subprocess so spawn flags, the copied environment, and
process-group reaping are the production ones. It speaks NDJSON and never
opens a credential file.
"""

from __future__ import annotations

import json
import os
import sys
import time
import traceback
from pathlib import Path
from typing import Any, Callable


PERMISSION_OPTIONS = [
    {"optionId": "always", "name": "Always", "kind": "allow_always"},
    {"optionId": "session", "name": "Session", "kind": "allow_session"},
    {"optionId": "allow", "name": "Allow", "kind": "allow_once"},
    {"optionId": "deny", "name": "Deny", "kind": "reject_once"},
]


class MemoryStore:
    """Public session-store shape: ``(session_id, key_or_patch)``."""

    def __init__(self) -> None:
        self.values: dict[tuple[str, str], Any] = {}
        self.calls: list[tuple] = []

    def get_model_config_value(self, session_id: str, key: str) -> Any:
        self.calls.append(("get", session_id, key))
        return self.values.get((session_id, key))

    def patch_model_config(self, session_id: str, patch: dict) -> None:
        self.calls.append(("patch", session_id, patch))
        for key, value in patch.items():
            self.values[(session_id, key)] = value


class ScopedStore:
    """Store whose public methods take only the key or the patch."""

    def __init__(self) -> None:
        self.values: dict[str, Any] = {}
        self.calls: list[tuple] = []

    def get_model_config_value(self, *args: Any) -> Any:
        self.calls.append(("get", args))
        if len(args) != 1:
            raise TypeError("session-scoped read")
        return self.values.get(args[0])

    def patch_model_config(self, *args: Any) -> None:
        self.calls.append(("patch", args))
        if len(args) != 1:
            raise TypeError("session-scoped patch")
        patch = args[0]
        if isinstance(patch, dict):
            self.values.update(patch)


class Agent:
    """Enough of an ``AIAgent`` for admission, binding, and interrupt hooks."""

    def __init__(
        self,
        session_id: str = "sess-1",
        platform: str = "cli",
        model: str | None = None,
        store: Any | None = None,
    ) -> None:
        self.session_id = session_id
        self.platform = platform
        self.model = model
        self.session_db = store if store is not None else MemoryStore()
        self._delegate_depth = 0
        self._persist_disabled = False
        self._oneshot_session = None


class McpProbe:
    """Stand-in counters for the delegated MCP listener."""

    def __init__(
        self,
        *,
        acquire: bool = True,
        bridge: str = "",
        bootstrap: str = "boot-secret",
    ) -> None:
        self.acquire_enabled = acquire
        self.bridge = bridge
        self.bootstrap = bootstrap
        self.fail_register = False
        self.acquires = 0
        self.releases = 0
        self.registers: list[Any] = []
        self.unregisters: list[Any] = []

    def acquire_listener(self) -> bool:
        if not self.acquire_enabled:
            return False
        self.acquires += 1
        return True

    def release_listener(self) -> None:
        self.releases += 1

    def register_child(self, agent: Any) -> str:
        if self.fail_register:
            raise RuntimeError("register_child failed")
        self.registers.append(agent)
        return self.bootstrap

    def bridge_path(self) -> str:
        return self.bridge

    def unregister_child(self, agent: Any) -> None:
        self.unregisters.append(agent)


class World:
    """One fake ``agy`` plus the agent and MCP probe a test drives."""

    def __init__(
        self,
        root: Path,
        home: Path,
        work: Path,
        binary: Path,
        config_path: Path,
        report_path: Path,
        spawn_log: Path,
        agent: Agent,
        mcp: McpProbe,
        slot: dict[str, str | None],
    ) -> None:
        self.root = root
        self.profile_dir = home
        self.work = work
        self.binary = binary
        self.config_path = config_path
        self.report_path = report_path
        self.spawn_log = spawn_log
        self.agent = agent
        self.mcp = mcp
        self.slot = slot

    def write(self, config: dict) -> None:
        _atomic_json(self.config_path, config)

    def report(self) -> dict:
        return read_report(self.report_path)

    def wait(self, pred: Callable[[dict], bool], timeout: float = 6.0) -> dict:
        return wait_report(self.report_path, pred, timeout=timeout)

    def spawns(self) -> int:
        if not self.spawn_log.exists():
            return 0
        lines = [line for line in self.spawn_log.read_text(encoding="utf-8").splitlines() if line.strip()]
        return len(lines)

    def activate(self) -> None:
        self.slot["bin"] = str(self.binary)


def make_agy_bin(directory: Path, config_path: Path, report_path: Path, spawn_log: Path) -> Path:
    """Write an executable whose baked paths select this child's files."""
    directory.mkdir(parents=True, exist_ok=True)
    tests_dir = Path(__file__).resolve().parent
    script = directory / "agy"
    script.write_text(
        "#!/usr/bin/env python3\n"
        "import os\n"
        "import sys\n"
        f"os.environ['AGY_FAKE_CONFIG'] = {str(config_path)!r}\n"
        f"os.environ['AGY_FAKE_REPORT'] = {str(report_path)!r}\n"
        f"os.environ['AGY_FAKE_SPAWN_LOG'] = {str(spawn_log)!r}\n"
        f"sys.path.insert(0, {str(tests_dir)!r})\n"
        "import fakes_proc\n"
        "fakes_proc.serve(sys.argv[1:])\n",
        encoding="utf-8",
    )
    script.chmod(0o755)
    return script


def read_report(path: Path) -> dict:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}


def wait_report(path: Path, pred: Callable[[dict], bool], timeout: float = 6.0) -> dict:
    deadline = time.monotonic() + timeout
    last: dict = {}
    while time.monotonic() < deadline:
        last = read_report(path)
        if pred(last):
            return last
        time.sleep(0.02)
    raise AssertionError(f"timed out waiting for agy report: {last!r}")


def _atomic_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload), encoding="utf-8")
    os.replace(tmp, path)


def boot(
    monkeypatch: Any,
    tmp_path: Path,
    *,
    name: str = "child",
    session_id: str = "sess-1",
    platform: str = "cli",
    model: str | None = None,
    acquire: bool = True,
    home: Path | None = None,
    work: Path | None = None,
    mcp: McpProbe | None = None,
    slot: dict[str, str | None] | None = None,
    activate_which: bool = True,
    store: Any | None = None,
    scope_isolation: bool = False,
) -> World:
    """Install patches and return a world whose ``agy`` is the fake child."""
    import mcp_attach
    import session_proc

    root = tmp_path / name
    root.mkdir(parents=True, exist_ok=True)
    home_path = home if home is not None else root / "home"
    work_path = work if work is not None else root / "work"
    home_path.mkdir(parents=True, exist_ok=True)
    work_path.mkdir(parents=True, exist_ok=True)
    config_path = root / "config.json"
    report_path = root / "report.json"
    spawn_log = root / "spawns.log"
    binary = make_agy_bin(root / "bin", config_path, report_path, spawn_log)
    probe = mcp if mcp is not None else McpProbe(acquire=acquire, bridge=str(root / "bridge.sock"))
    if mcp is None:
        probe.bridge = str(root / "bridge.sock")
    which_slot = slot if slot is not None else {"bin": None}
    world = World(
        root=root,
        home=home_path,
        work=work_path,
        binary=binary,
        config_path=config_path,
        report_path=report_path,
        spawn_log=spawn_log,
        agent=Agent(session_id=session_id, platform=platform, model=model, store=store),
        mcp=probe,
        slot=which_slot,
    )
    if activate_which or which_slot.get("bin") is None:
        which_slot["bin"] = str(binary)
    monkeypatch.setenv("HERMES_HOME", str(home_path))
    if not scope_isolation:
        monkeypatch.setenv("HERMES_AGY_SCOPE_ISOLATION", "0")
    monkeypatch.setattr(session_proc, "resolve_agent_cwd", lambda: work_path)
    monkeypatch.setattr(
        session_proc.shutil,
        "which",
        lambda cmd: str(which_slot["bin"]) if cmd == "agy" else None,
    )
    monkeypatch.setattr(mcp_attach, "acquire_listener", probe.acquire_listener)
    monkeypatch.setattr(mcp_attach, "release_listener", probe.release_listener)
    monkeypatch.setattr(mcp_attach, "register_child", probe.register_child)
    monkeypatch.setattr(mcp_attach, "bridge_path", probe.bridge_path)
    monkeypatch.setattr(session_proc, "unregister_child", probe.unregister_child)
    _atomic_json(config_path, {})
    return world


def serve(argv: list[str]) -> None:
    """Speak ACP on stdio until the parent closes the pipe or asks us to exit."""
    del argv
    config_path = os.environ.get("AGY_FAKE_CONFIG", "")
    report_path = os.environ.get("AGY_FAKE_REPORT", "")
    spawn_log = os.environ.get("AGY_FAKE_SPAWN_LOG", "")
    state: dict[str, Any] = {
        "pid": os.getpid(),
        "argv": list(sys.argv),
        "env": {
            "HOME": os.environ.get("HOME"),
            "HERMES_HOME": os.environ.get("HERMES_HOME"),
            "HERMES_DELEGATED_MCP_SOCKET": os.environ.get("HERMES_DELEGATED_MCP_SOCKET"),
            "HERMES_DELEGATED_MCP_BOOTSTRAP": os.environ.get("HERMES_DELEGATED_MCP_BOOTSTRAP"),
        },
        "env_keys": sorted(os.environ.keys()),
        "methods": [],
        "notifications": [],
        "permission_results": [],
        "permissions_sent": [],
    }
    _append_line(spawn_log, {"pid": state["pid"], "argv": state["argv"]})
    _write_state(report_path, state)
    try:
        _Server(config_path, report_path, state).run()
    except BaseException:
        state["crash"] = traceback.format_exc()
        _write_state(report_path, state)
        traceback.print_exc()
        os._exit(1)


class _Server:
    def __init__(self, config_path: str, report_path: str, state: dict) -> None:
        self.config_path = config_path
        self.report_path = report_path
        self.state = state
        self.cfg: dict = {}
        self.prompt_index = 0
        self.waiting: dict | None = None
        self.hung: dict | None = None
        # Opt-in: hold the terminal prompt result until a later session/prompt
        # so a reused child can emit a late update into the next turn.
        self._held_prompt: dict | None = None
        self._held_cancelled = False
        self._out = sys.stdout.buffer

    def run(self) -> None:
        import select

        buf = bytearray()
        stdin = sys.stdin.buffer.fileno()
        while True:
            self.cfg = _load_config(self.config_path, self.cfg)
            try:
                ready, _, _ = select.select([stdin], [], [], 0.2)
            except (OSError, ValueError):
                return
            if not ready:
                continue
            try:
                chunk = os.read(stdin, 65536)
            except OSError:
                return
            if not chunk:
                _write_state(self.report_path, self.state)
                return
            buf.extend(chunk)
            while b"\n" in buf:
                line, _, rest = buf.partition(b"\n")
                del buf[: len(line) + 1]
                text = line.strip()
                if not text:
                    continue
                try:
                    message = json.loads(text.decode("utf-8"))
                except (UnicodeDecodeError, json.JSONDecodeError):
                    continue
                if isinstance(message, dict):
                    self._on_message(message)

    def _on_message(self, message: dict) -> None:
        if "method" not in message and "id" in message and ("result" in message or "error" in message):
            self.state["permission_results"].append(
                {"id": message.get("id"), "result": message.get("result"), "error": message.get("error")}
            )
            self._flush()
            if self.waiting is not None and message.get("id") in self.waiting["pending"]:
                self.waiting["pending"].discard(message.get("id"))
                self._flush()
                if not self.waiting["pending"]:
                    spec = self.waiting.get("spec") or {}
                    if isinstance(spec, dict) and spec.get("startup_gate"):
                        self._finish_startup_gate()
                    else:
                        self._finish_prompt()
                return
        method = message.get("method")
        if not isinstance(method, str):
            return
        params = message.get("params") if isinstance(message.get("params"), dict) else {}
        if "id" not in message or message.get("id") is None:
            self.state["notifications"].append({"method": method, "params": params})
            self._flush()
            if method == "session/cancel" and self._held_prompt is not None:
                self._held_cancelled = True
                self.state["held_cancelled"] = True
                self._flush()
                return
            if method == "session/cancel" and self.hung is not None and self.hung.get("method") != "session/prompt":
                hung = self.hung
                self.hung = None
                self._send_result(hung["id"], self._success(str(hung.get("method") or ""), {}))
            if method == "session/cancel" and self.waiting is not None:
                spec = dict(self.waiting["spec"])
                spec["stopReason"] = "cancelled"
                spec["usage"] = None
                self.waiting["spec"] = spec
                self.waiting["pending"].clear()
                self._finish_prompt()
            return
        self.state["methods"].append({"method": method, "id": message.get("id"), "params": params})
        self._flush()
        if method in set(self.cfg.get("die_on") or []):
            self._die()
        if method in set(self.cfg.get("hang_on") or []):
            self.hung = {"id": message["id"], "method": method}
            return
        error = (self.cfg.get("errors") or {}).get(method)
        if isinstance(error, dict):
            self._send_error(message["id"], error)
            return
        if method == "session/prompt":
            self._begin_prompt(message["id"])
            return
        if method in {"session/new", "session/resume", "session/load"}:
            self._raw_updates(self.cfg.get("startup_updates"))
        if self._open_startup_permission_gate(method, message, params):
            return
        self._send_result(message["id"], self._success(method, params))

    def _open_startup_permission_gate(self, method: str, message: dict, params: dict) -> bool:
        """Hold one startup RPC until its permission is cancelled, emitting updates first."""
        gate = self.cfg.get("startup_permission")
        if not isinstance(gate, dict):
            return False
        methods = gate.get("methods")
        if not isinstance(methods, list) or method not in methods:
            return False
        self._raw_updates(gate.get("updates"))
        perm = gate.get("permission") if isinstance(gate.get("permission"), dict) else {}
        perm_id = perm.get("id", gate.get("id", 8801))
        self._send_permission(perm_id, perm or {"id": perm_id, "toolCall": {"name": "shell"}})
        self.waiting = {
            "msg_id": message.get("id"),
            "spec": {"startup_gate": True, "method": method, "params": params},
            "pending": {perm_id},
        }
        return True

    def _finish_startup_gate(self) -> None:
        if self.waiting is None:
            return
        spec = self.waiting.get("spec") if isinstance(self.waiting.get("spec"), dict) else {}
        msg_id = self.waiting.get("msg_id")
        self.waiting = None
        method = str(spec.get("method") or "")
        params = spec.get("params") if isinstance(spec.get("params"), dict) else {}
        self._send_result(msg_id, self._success(method, params))

    def _begin_prompt(self, msg_id: Any) -> None:
        self._emit_held_reuse_update()
        spec = self._next_prompt()
        late = spec.get("late_update_on_reuse")
        if isinstance(late, str) and late:
            self._held_prompt = {"msg_id": msg_id, "spec": spec}
            self._held_cancelled = False
            self.state["held_prompt"] = True
            self._flush()
            return
        cold = spec.get("cold_stderr")
        if isinstance(cold, str) and cold:
            sys.stderr.write(cold)
            sys.stderr.flush()
        error = spec.get("error")
        if isinstance(error, dict):
            self._send_error(msg_id, error)
            return
        for text in spec.get("updates_before") or []:
            self._update(str(text))
        self._raw_updates(spec.get("raw_updates_before"))
        if spec.get("cold_update"):
            self._update("context deadline exceeded during mcp preload")
        perms: list[dict] = []
        if isinstance(spec.get("permission"), dict):
            perms.append(spec["permission"])
        extra = spec.get("permissions")
        if isinstance(extra, list):
            perms.extend(item for item in extra if isinstance(item, dict))
        pending: set[Any] = set()
        for perm in perms:
            perm_id = perm.get("id", 9001)
            pending.add(perm_id)
            self._send_permission(perm_id, perm)
        for text in spec.get("updates_during") or []:
            self._update(str(text))
        self._raw_updates(spec.get("raw_updates_during"))
        if pending:
            self.waiting = {"msg_id": msg_id, "spec": spec, "pending": pending}
            return
        for text in spec.get("updates_after") or []:
            self._update(str(text))
        self._raw_updates(spec.get("raw_updates_after"))
        if spec.get("die_after_updates"):
            self._die()
        if spec.get("hang_after_updates"):
            return
        error_after = spec.get("error_after_updates")
        if isinstance(error_after, dict):
            self._send_error(msg_id, error_after)
            return
        self._send_result(msg_id, _prompt_result(spec))

    def _emit_held_reuse_update(self) -> None:
        """If a cancelled prompt was held, leak its update into the next prompt.

        Only a reused child sees the next ``session/prompt``. A reaped child
        never reaches this, so the replacement turn stays clean.
        """
        held = self._held_prompt
        if not isinstance(held, dict) or not self._held_cancelled:
            return
        raw_spec = held.get("spec")
        spec = raw_spec if isinstance(raw_spec, dict) else {}
        late = spec.get("late_update_on_reuse")
        if isinstance(late, str) and late:
            self._update(late)
        self._send_result(held.get("msg_id"), {"stopReason": "cancelled"})
        self._held_prompt = None
        self._held_cancelled = False
        self.state["held_prompt"] = False
        self._flush()

    def _finish_prompt(self) -> None:
        if self.waiting is None:
            return
        spec = self.waiting["spec"]
        msg_id = self.waiting["msg_id"]
        self.waiting = None
        for text in spec.get("updates_after") or []:
            self._update(str(text))
        self._raw_updates(spec.get("raw_updates_after"))
        if spec.get("die_after_updates"):
            self._die()
        if spec.get("hang_after_updates"):
            return
        error_after = spec.get("error_after_updates")
        if isinstance(error_after, dict):
            self._send_error(msg_id, error_after)
            return
        self._send_result(msg_id, _prompt_result(spec))

    def _raw_updates(self, updates: Any) -> None:
        """Emit verbatim ``session/update`` payloads from the prompt spec."""
        if not isinstance(updates, list):
            return
        for payload in updates:
            if isinstance(payload, dict):
                self._emit(
                    {
                        "jsonrpc": "2.0",
                        "method": "session/update",
                        "params": {"update": payload},
                    }
                )

    def _next_prompt(self) -> dict:
        prompts = self.cfg.get("prompts")
        if not isinstance(prompts, list) or not prompts:
            prompts = [{"updates_before": ["ok"], "stopReason": "end_turn"}]
        index = self.prompt_index if self.prompt_index < len(prompts) else len(prompts) - 1
        self.prompt_index += 1
        item = prompts[index]
        return item if isinstance(item, dict) else {}

    def _success(self, method: str, params: dict) -> dict:
        if method == "initialize":
            info = self.cfg.get("initialize")
            if isinstance(info, dict):
                return info
            return {"agentInfo": {"version": "1.0.0"}}
        if method == "session/new":
            session_id = self.cfg.get("session_id")
            if not isinstance(session_id, str):
                session_id = "acp-new"
            return self._session_payload(session_id)
        if method in {"session/resume", "session/load"}:
            session_id = params.get("sessionId")
            if not isinstance(session_id, str):
                return {}
            return self._session_payload(session_id)
        if method == "session/fork":
            forked = self.cfg.get("fork_session_id")
            if not isinstance(forked, str) or not forked:
                forked = "acp-forked"
            return self._session_payload(forked)
        if method == "session/close":
            return {}
        return {}

    def _session_payload(self, session_id: str) -> dict:
        result: dict[str, Any] = {"sessionId": session_id}
        models = self.cfg.get("session_models")
        if isinstance(models, dict):
            result["models"] = dict(models)
        current = self.cfg.get("current_model_id")
        if isinstance(current, str) and current:
            models_map = result.get("models")
            if not isinstance(models_map, dict):
                models_map = {}
                result["models"] = models_map
            models_map.setdefault("currentModelId", current)
        if isinstance(self.cfg.get("config_options"), list):
            result["configOptions"] = self.cfg["config_options"]
        if isinstance(self.cfg.get("modes"), dict):
            result["modes"] = self.cfg["modes"]
        if isinstance(self.cfg.get("tier"), dict):
            result["_meta"] = {"antigravity": {"tier": self.cfg["tier"]}}
        return result

    def _send_permission(self, perm_id: Any, perm: dict) -> None:
        tool = perm.get("toolCall") if isinstance(perm.get("toolCall"), dict) else {}
        options = perm.get("options") if isinstance(perm.get("options"), list) else list(PERMISSION_OPTIONS)
        self.state["permissions_sent"].append(perm_id)
        self._emit(
            {
                "jsonrpc": "2.0",
                "id": perm_id,
                "method": "session/request_permission",
                "params": {"toolCall": tool, "options": options},
            }
        )
        self._flush()

    def _update(self, text: str) -> None:
        self._emit(
            {
                "jsonrpc": "2.0",
                "method": "session/update",
                "params": {
                    "update": {
                        "sessionUpdate": "agent_message_chunk",
                        "content": {"type": "text", "text": text},
                    }
                },
            }
        )

    def _send_result(self, msg_id: Any, result: dict) -> None:
        self._emit({"jsonrpc": "2.0", "id": msg_id, "result": result})

    def _send_error(self, msg_id: Any, error: dict) -> None:
        self._emit(
            {
                "jsonrpc": "2.0",
                "id": msg_id,
                "error": {
                    "code": error.get("code"),
                    "message": str(error.get("message") or ""),
                },
            }
        )

    def _emit(self, message: dict) -> None:
        self._out.write((json.dumps(message, separators=(",", ":")) + "\n").encode("utf-8"))
        self._out.flush()

    def _flush(self) -> None:
        _write_state(self.report_path, self.state)

    def _die(self) -> None:
        text = self.cfg.get("stderr")
        if isinstance(text, str) and text:
            sys.stderr.write(text)
            sys.stderr.flush()
        self._flush()
        os._exit(int(self.cfg.get("exit_code", 1)))


def _prompt_result(spec: dict) -> dict:
    result: dict[str, Any] = {"stopReason": spec.get("stopReason") or "end_turn"}
    if "usage" in spec and spec.get("usage") is not None:
        result["usage"] = spec["usage"]
    return result


def _load_config(path: str, previous: dict) -> dict:
    if not path:
        return previous
    try:
        loaded = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return previous
    return loaded if isinstance(loaded, dict) else previous


def _write_state(path: str, state: dict) -> None:
    if not path:
        return
    try:
        _atomic_json(Path(path), state)
    except OSError:
        return


def _append_line(path: str, payload: dict) -> None:
    if not path:
        return
    try:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        with open(path, "a", encoding="utf-8") as handle:
            handle.write(json.dumps(payload) + "\n")
    except OSError:
        return
