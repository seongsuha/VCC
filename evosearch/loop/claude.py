"""Running Claude Code as a subprocess, and writing down what it did.

    claude --dangerously-skip-permissions -p <prompt>
           --output-format stream-json --verbose
           --model <model> --effort <effort>
           --setting-sources ""                 the operator's own Claude config is ignored
           --disable-slash-commands             and so are their skills
           --strict-mcp-config --plugin-dir <empty>
           --tools Read,Glob,Grep,Write,Edit,Bash,Agent
           --allowedTools Read Glob Grep Write Edit Bash Agent
           --append-system-prompt <SKILL.md, pasted in whole>

**The skill is not loaded by the CLI's skill mechanism.** It is read off disk and appended to the
system prompt, with the CLI's own skill loading switched off. That is deliberate and it is why a run is
reproducible: the exact bytes the proposer was given are the bytes in the workspace's `SKILL.md`, and
they are written to the session log as sent. Nothing depends on what is installed on the machine.

**Four environment facts.** `CLAUDECODE` is dropped, because a nested invocation inherits it and
behaves differently. The API key is dropped so the subscription pays rather than the API quota. Every
credential the services name is dropped, because the proposer runs a shell and a credential it was
handed is one it can write into its logs. `TMPDIR` and `CLAUDE_CODE_TMPDIR` are set to the project's
own `tmp/`, never `/tmp`. The environment is built as a dict and handed to the child rather than
mutated and restored, so the parent's is never touched.

**What the flags do not exclude.** With the full flag set the CLI reports `slash_commands` empty —
as asked — but still lists its built-in `skills` and `agents`, and a `memory_paths.auto` pointing at
a per-directory memory store. Two of those matter:

* **auto-memory is a channel between iterations.** Every attempt runs in the same workspace, so the
  directory persists across them. `clear_auto_memory` deletes it after each session, because
  `feedback.md` being the only thing the proposer knows about the past is a claim the comparison rests
  on, not a preference.
* **built-in skills and agents come from the machine, not the experiment.** They are recorded on every
  session rather than assumed away, so two runs that differ here differ visibly.

`--bare` would exclude all of it in one flag, but it also forces `ANTHROPIC_API_KEY` auth — the help is
explicit that OAuth and the keychain are never read under it — which trades a subscription run for a
metered one, so it is not passed.
"""

from __future__ import annotations

import json
import os
import shutil
import signal
import subprocess
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

from evosearch import services

__all__ = ["Session", "run", "build_command", "build_env", "parse_stream",
           "TOOLS_DEFAULT", "PROJECT"]

PROJECT = Path(__file__).resolve().parent.parent.parent

#: What the proposer may do. `Agent` — spawning subagents — is enabled and counted per iteration,
#: because whether it is worth offering should rest on how often it is actually used rather than on
#: a guess.
TOOLS_DEFAULT = ("Read", "Glob", "Grep", "Write", "Edit", "Bash", "Agent")

#: A directory with no plugins in it, so `--plugin-dir` has something to point at.
EMPTY_PLUGINS = PROJECT / "tmp" / "empty_plugins"

#: From the CLI's `system/init` event — what it says it actually loaded, as against what the flags
#: asked for. Recorded on every session because the two are not the same: with `--setting-sources ""`
#: and `--disable-slash-commands`, `slash_commands` comes back empty but `skills` and `agents` still
#: list the CLI's built-ins. **Anything in here that varies between machines is a difference between
#: two runs of the same experiment.**
_ENVIRONMENT_KEYS = ("model", "claude_code_version", "apiKeySource", "permissionMode",
                     "tools", "skills", "agents", "plugins", "mcp_servers", "memory_paths")


@dataclass
class Session:
    """One `claude -p` invocation, parsed."""

    exit_code: int
    timed_out: bool
    duration_s: float
    text: str = ""
    session_id: str = ""
    cost_usd: float = 0.0
    tokens: dict = field(default_factory=dict)
    tool_calls: list = field(default_factory=list)
    files_written: list = field(default_factory=list)
    files_read: list = field(default_factory=list)
    stderr: str = ""
    command: list = field(default_factory=list)
    cwd: str = ""
    #: What the CLI said it had loaded, from its `system/init` event. See `_ENVIRONMENT_KEYS`.
    environment: dict = field(default_factory=dict)

    @property
    def ok(self) -> bool:
        return self.exit_code == 0 and not self.timed_out

    def counts(self) -> dict:
        """Tool calls by name — whether a tool is worth offering rests on this number."""
        out: dict = {}
        for call in self.tool_calls:
            out[call["name"]] = out.get(call["name"], 0) + 1
        return out


# ── the command ───────────────────────────────────────────────────────────────

def build_command(prompt: str, model: str, system_prompt: str | None = None,
                  allowed_tools: tuple | list = TOOLS_DEFAULT,
                  effort: str | None = "high") -> list[str]:
    """The CLI invocation. Every flag is in the module docstring."""
    EMPTY_PLUGINS.mkdir(parents=True, exist_ok=True)
    command = [
        "claude", "--dangerously-skip-permissions",
        "-p", prompt,
        "--output-format", "stream-json", "--verbose",
        "--model", model,
        # The operator's own settings, skills, MCP servers and plugins are all excluded. A run must not
        # depend on whose machine it started from.
        "--setting-sources", "",
        "--disable-slash-commands",
        "--strict-mcp-config",
        "--plugin-dir", str(EMPTY_PLUGINS),
    ]
    if allowed_tools:
        command += ["--tools", ",".join(allowed_tools), "--allowedTools", *allowed_tools]
    if system_prompt:
        command += ["--append-system-prompt", system_prompt]
    if effort:
        command += ["--effort", effort]
    return command


def build_env(tmpdir: Path | str | None = None) -> dict:
    """The child's environment. The four facts in the module docstring, and nothing else changed."""
    env = dict(os.environ)
    env.pop("CLAUDECODE", None)                # a nested invocation behaves differently
    env.pop("ANTHROPIC_API_KEY", None)         # subscription auth, not API quota
    # The proposer runs a shell and writes what it sees into its own logs, so a credential it was
    # handed is one it can publish. It needs none of them.
    for name in services.secret_names():
        env.pop(name, None)

    tmp = Path(tmpdir) if tmpdir else PROJECT / "tmp"
    tmp.mkdir(parents=True, exist_ok=True)
    env["TMPDIR"] = str(tmp)
    env["CLAUDE_CODE_TMPDIR"] = str(tmp)
    return env


# ── running it ────────────────────────────────────────────────────────────────

def run(prompt: str, cwd: Path | str, model: str, system_prompt: str | None = None,
        allowed_tools: tuple | list = TOOLS_DEFAULT, timeout_s: int = 2400,
        effort: str | None = "high", log_dir: Path | str | None = None,
        tmpdir: Path | str | None = None, clear_memory: bool = True) -> Session:
    """Launch, wait, parse, and write the session down.

    A timeout is not an exception here. It comes back as a `Session` with `timed_out` set and whatever
    the process managed to emit before it was killed — which is the interesting part, because a
    proposer that ran out of time was usually most of the way through something.
    """
    command = build_command(prompt, model, system_prompt, allowed_tools, effort)
    env = build_env(tmpdir)
    started = time.time()

    exit_code, stdout, stderr, timed_out = _spawn(command, Path(cwd), env, timeout_s)
    session = parse_stream(stdout or "")
    session.exit_code = exit_code
    session.timed_out = timed_out
    session.duration_s = round(time.time() - started, 1)
    session.stderr = (stderr or "")[-4000:]
    session.command = command
    session.cwd = str(cwd)

    if clear_memory:
        session.environment["auto_memory_cleared"] = clear_auto_memory(session)
    if log_dir is not None:
        _write_logs(Path(log_dir), session, stdout or "", prompt, system_prompt)
    return session


def clear_auto_memory(session: Session) -> bool:
    """Delete the CLI's per-directory auto-memory after the session.

    **This closes a channel the design says does not exist.** Claude Code keeps a memory directory
    keyed on the working directory, and every attempt of every iteration runs in the same workspace. So
    without this, iteration 4 could read what iteration 3 wrote about itself — and `feedback.md` would
    no longer be what the proposer sees of the past, which is a claim the whole comparison rests on.

    The path is taken from the CLI's own `init` event rather than reconstructed, and the deletion is
    refused unless it sits under `.claude/projects/`. Guessing at a slug and then calling `rmtree` on
    the guess is not a thing to do.
    """
    path = (session.environment.get("memory_paths") or {}).get("auto")
    if not path:
        return False
    target = Path(path)
    if ".claude/projects/" not in str(target) or target.name != "memory":
        return False
    try:
        if target.is_dir():
            shutil.rmtree(target)
            return True
    except OSError:
        pass
    return False


def _spawn(command: list[str], cwd: Path, env: dict, timeout_s: int):
    """Run it in its own process group, so a timeout kills the children too.

    `claude` spawns tools, which spawn processes. Killing only the parent leaves those running against
    a workspace the loop is about to write to.
    """
    try:
        process = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                                   stdin=subprocess.DEVNULL, text=True, cwd=str(cwd), env=env,
                                   start_new_session=True)
    except FileNotFoundError:
        return 127, "", ("the `claude` CLI is not on PATH. The proposer runs it as a subprocess, so "
                         "it has to be installed and logged in on the machine the loop runs from."), False
    except OSError as failure:
        return 126, "", f"could not start the proposer: {failure}", False

    try:
        stdout, stderr = process.communicate(timeout=timeout_s)
        return process.returncode, stdout, stderr, False
    except subprocess.TimeoutExpired:
        _kill_group(process)
        stdout, stderr = process.communicate()
        note = f"\nthe proposer was killed after {timeout_s}s\n"
        return (process.returncode if process.returncode is not None else -signal.SIGKILL,
                stdout, (stderr or "") + note, True)


def _kill_group(process: subprocess.Popen) -> None:
    try:
        os.killpg(os.getpgid(process.pid), signal.SIGKILL)
    except (ProcessLookupError, PermissionError, OSError):
        try:
            process.kill()
        except OSError:
            pass


# ── reading the stream back ───────────────────────────────────────────────────

def parse_stream(stdout: str) -> Session:
    """Newline-delimited JSON from `--output-format stream-json`.

    Tolerant on purpose: a killed process leaves a half-written last line, and the twenty complete lines
    before it are still the record of what happened.
    """
    session = Session(exit_code=0, timed_out=False, duration_s=0.0)
    tokens = {"input_tokens": 0, "output_tokens": 0}
    text: list[str] = []
    by_id: dict = {}

    for line in (stdout or "").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            event = json.loads(line)
        except ValueError:
            continue
        if not isinstance(event, dict):
            continue

        kind = event.get("type")
        if kind == "system" and event.get("subtype") == "init":
            session.environment = {k: event[k] for k in _ENVIRONMENT_KEYS if k in event}

        elif kind == "assistant":
            message = event.get("message", {})
            usage = message.get("usage", {}) or {}
            for key in ("input_tokens", "output_tokens", "cache_creation_input_tokens",
                        "cache_read_input_tokens"):
                if key in usage:
                    tokens[key] = tokens.get(key, 0) + (usage[key] or 0)
            for block in message.get("content", []) or []:
                if not isinstance(block, dict):
                    continue
                if block.get("type") == "text":
                    text.append(block.get("text", ""))
                elif block.get("type") == "tool_use":
                    call = {"name": block.get("name", "?"), "input": block.get("input", {}),
                            "is_error": False}
                    session.tool_calls.append(call)
                    by_id[block.get("id", "")] = call

        elif kind == "user":
            for block in event.get("message", {}).get("content", []) or []:
                if isinstance(block, dict) and block.get("type") == "tool_result":
                    call = by_id.get(block.get("tool_use_id", ""))
                    if call is not None:
                        call["is_error"] = bool(block.get("is_error"))
                        call["output_chars"] = len(str(block.get("content", "")))

        elif kind == "rate_limit_event":
            session.environment["rate_limit_status"] = (event.get("rate_limit_info") or {}).get("status")

        elif kind == "result":
            session.session_id = event.get("session_id", "") or session.session_id
            session.cost_usd = event.get("total_cost_usd", 0.0) or session.cost_usd
            final = event.get("usage", {}) or {}
            for key in ("input_tokens", "output_tokens"):
                if key in final:
                    tokens[key] = final[key]

    for call in session.tool_calls:
        path = (call.get("input") or {}).get("file_path")
        if not path:
            continue
        if call["name"] in ("Write", "Edit") and path not in session.files_written:
            session.files_written.append(path)
        elif call["name"] == "Read" and path not in session.files_read:
            session.files_read.append(path)

    session.text = "\n".join(t for t in text if t).strip()
    session.tokens = tokens
    return session


# ── the record ────────────────────────────────────────────────────────────────

def _write_logs(log_dir: Path, session: Session, stdout: str, prompt: str,
                system_prompt: str | None) -> None:
    """Four files, and none of them may raise into the loop.

    `prompt.txt` and `skill.txt` are the point of the exercise. After the run, "what was the proposer
    actually told" is answerable by reading two files rather than by reconstructing a command line from
    a config and hoping the config has not changed since.
    """
    try:
        log_dir.mkdir(parents=True, exist_ok=True)
        (log_dir / "stream.jsonl").write_text(stdout)
        (log_dir / "prompt.txt").write_text(prompt)
        if system_prompt is not None:
            (log_dir / "skill.txt").write_text(system_prompt)

        record = asdict(session)
        # The command carries the whole skill and the whole prompt as arguments, which would make this
        # file unreadable. Each is replaced by the name of the file holding it — **matched by value,
        # not by length**, because a long task prompt matched by length would be named `<skill.txt>`,
        # and the one file meant to say what was sent would say the wrong thing.
        long = {system_prompt: "<skill.txt>", prompt: "<prompt.txt>"}
        record["command"] = [long.get(argument, argument) for argument in session.command]
        record["tool_counts"] = session.counts()
        (log_dir / "session.json").write_text(json.dumps(record, indent=1, default=str) + "\n")
    except OSError:
        pass
