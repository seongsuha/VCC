"""shell — the whole toolset of the raw_files representation.

The other representations answer "how should this corpus be organised for search?". `raw_files`
declines the question: the files are already in directories, and `grep` is a retrieval system.

The agent gets read-only commands inside the corpus directory, composed the way a shell composes
them: pipes, chains, and `xargs`. Refusing composition would not make this a smaller shell, it would
make it a different tool — most of what a shell is for is putting one command's output into the
next, and an agent that cannot do that names every file by hand, one turn each.

Two boundaries, and they are not held the same way.

**Writing to the corpus is closed by the filesystem.** The corpus is read-only on disk, which holds for
every code path rather than only this one. The checks here refuse redirection to a file and the
in-place flags as well, but they do not parse `awk` or `sed` scripts, so they are not what closes it.

**Reading outside the corpus rests on the checks alone** — no absolute path, no `..`, no redirection
to a file, no command substitution, no variable, `~` or brace expansion — and on the command
inheriting nothing of the caller's environment but `PATH` and the locale. That is sound for commands
whose arguments can be read as arguments, but `awk` and `sed` carry scripting languages of their own
that are not parsed here.
`awk`'s `system()` is refused by name; `sed`'s `e` is not. So this side holds against mistakes rather than against
intent, which is the right shape for a solver we run ourselves against a corpus we own — but it is
worth knowing which of the two guarantees is which.
"""

from __future__ import annotations

import os
import shlex
import string
import subprocess
from pathlib import Path
from typing import Any

from evosearch.tools.base import Tool, ToolError

#: Every command the agent may run. All of them read; none of them writes without a redirection,
#: which is refused separately.
ALLOWED = {
    # finding and reading
    "ls", "find", "cat", "head", "tail", "wc",
    # searching and reshaping text
    "grep", "sed", "awk", "cut", "sort", "uniq", "tr", "nl", "rev", "tac", "column",
    "comm", "join", "paste", "diff", "jq",
    # composing one command's output into the next
    "xargs", "echo", "printf", "basename", "dirname",
}

#: Arguments that turn an allowed command into a destructive one. Checking the first word is not
#: enough: `find` deletes with `-delete` and runs anything with `-exec`, and `sed -i` rewrites the
#: file it reads. All three are arguments, so a check that only looks at the command name lets them
#: straight through.
FORBIDDEN_ARGUMENTS = {
    "-delete": "find -delete removes files",
    "-exec": "find -exec runs another command, which is a way past this list",
    "-execdir": "find -execdir runs another command, which is a way past this list",
    "-ok": "find -ok runs another command, which is a way past this list",
    "-fprint": "find -fprint writes a file",
    "-fprintf": "find -fprintf writes a file",
    "-i": "sed -i rewrites the file in place",
    "--in-place": "sed --in-place rewrites the file in place",
}

#: Refused wherever it appears in the command, before anything is parsed. Each one either writes, or
#: puts text into the command that the checks below would never see.
#:
#: Chaining is deliberately absent. `;`, `&&`, `||` and `&` are split on instead, and every piece is
#: checked like any other command, the same way the commands of a pipeline are.
FORBIDDEN_SYNTAX = {
    "$(": "command substitution puts text into the command that these checks never see",
    "`": "backticks substitute a command, same as $(",
    "\n": "a newline starts a second command, and shell=True runs every line it is given",
    "\r": "a carriage return starts a second command",
    "system(": "awk's system() runs another command, and its script is one opaque argument",
}

#: Expansions bash makes outside single quotes, after these checks have read the command. Each turns
#: an argument that looks local into a path anywhere: `$PROJECT_ROOT/x`, `~/x` and `{..,x}/y`.
EXPANSIONS = {
    "$": "a `$` outside single quotes expands a variable; put a literal `$` inside single quotes",
    "~": "`~` expands to a home directory outside the corpus",
    "{": "a brace list expands into paths that are never checked",
}

#: What may follow a `$` for bash to expand it: a name, a positional or special parameter, a brace or
#: a parenthesis. After anything else — the `$` that ends a `grep` pattern, say — it is a literal `$`.
EXPANDS_AFTER_DOLLAR = set(string.ascii_letters + string.digits + "_{(@*#?$!-")

#: Escapes inside `$'...'` that can spell any character, `/` and `.` included. `\t` and the other
#: plain escapes cannot.
SPELLING_ESCAPES = set("xuUc01234567")

#: What the command inherits from the process the agent runs in. Everything else stays behind, so
#: no credential or project path is there to be printed.
INHERITED = ("PATH", "LANG")

#: The punctuation bash acts on rather than passes to a command. Given to the lexer, so that quoting
#: decides which occurrences count — a `|` inside a `grep` pattern is part of the pattern, and a `>`
#: inside an `awk` script is a comparison.
PUNCTUATION = "|&;<>"

#: Of that punctuation, the part that redirects. A token made only of these sends a stream somewhere,
#: and where it goes decides whether it is allowed; a token made only of the rest ends one command
#: and starts the next.
REDIRECTS = "<>"

#: The only places a redirect may point. `/dev/null` is the discard rather than a file, and a bare
#: stream number names a stream that is already open, so neither writes anything — which is the whole
#: reason redirection is refused. Silencing errors is how a shell is ordinarily written, and a tool
#: that refuses it refuses a habit rather than a capability.
DISCARDS = {"/dev/null", "1", "2"}

#: Why a redirect to anywhere else is refused, by the direction it points. The two are refused for
#: different reasons, and a reader given the wrong one has to guess what the tool actually objects to.
REFUSED_REDIRECT = {
    ">": "this tool cannot write files",
    "<": "give the file as an argument instead, so that it can be checked against the corpus",
}

#: `xargs` flags that swallow the next token, so the command it runs is not the token after them.
XARGS_FLAGS_WITH_VALUE = {"-n", "-I", "-i", "-P", "-a", "-d", "-s", "-L", "-E", "-e", "--replace",
                          "--max-args", "--max-procs", "--arg-file", "--delimiter", "--max-lines"}

#: Budget rather than safety: what one command may spend, and what one reply may carry back.
TIMEOUT_SECONDS = 30
MAX_OUTPUT_CHARS = 20_000


class ShellTool(Tool):
    name = "shell"
    description = (
        "Run a read-only shell command inside the corpus directory. "
        f"Available commands: {', '.join(sorted(ALLOWED))}. Paths are relative to the corpus root; "
        "you cannot read outside it."
    )
    parameters = [
        # Three examples of a command. What is refused is said too, since a list of what works reads
        # as a list of everything that does, and the rest is then discovered one refused turn at a
        # time.
        {"name": "command", "type": "string", "required": True,
         "description": 'A command, e.g. "ls", "find . -name clips_metadata.json", or '
                        '"grep -n \'search term\' relative/path/clips_metadata.json". '
                        'Pipes, `;`, `&&` and `2>/dev/null` all '
                        'work. There are no shell keywords such as `for` and `while`, no `$( )` '
                        'or `$` variables outside single quotes, and nothing can be written to a '
                        'file.'},
    ]

    def run(self, command: str = "", **_: Any) -> Any:
        root = self.backend.corpus_root
        if root is None:
            raise ToolError("no corpus root is attached — attach() has not run, or it failed")
        if not command.strip():
            raise ToolError("give a command to run")

        self._check(command)
        environment = {key: value for key, value in os.environ.items()
                       if key in INHERITED or key.startswith("LC_")}
        completed = subprocess.run(
            command, shell=True, cwd=str(root), env=environment, capture_output=True, text=True,
            errors="replace", timeout=self.settings.get("timeout", TIMEOUT_SECONDS))

        output = completed.stdout
        limit = self.settings.get("max_output_chars", MAX_OUTPUT_CHARS)
        truncated = len(output) > limit
        result: dict[str, Any] = {"output": output[:limit] if truncated else output}
        if truncated:
            result["note"] = (f"output was cut at {limit:,} characters — narrow the command, "
                              f"or pipe through head")
        if completed.returncode != 0 and completed.stderr:
            result["stderr"] = completed.stderr[:2000]
        return result

    @staticmethod
    def _check(command: str) -> None:
        """Refuse anything that writes, escapes the corpus, or is not on the list.

        Checked before running rather than sandboxed after, because the failure modes here are
        reading the answer key and writing outside the corpus, and both are unrecoverable once
        they have happened.

        Every piece of the command is checked the same way, whether the pieces were joined by a pipe
        or by `;`. That is what makes chaining safe to allow: a chain is not a way past the list, it
        is several commands each of which has to be on it.
        """
        for text, why in FORBIDDEN_SYNTAX.items():
            if text in command:
                raise ToolError(f"{text!r} is not allowed: {why}.")

        expansion = _expansion(command)
        if expansion:
            raise ToolError(f"{expansion!r} is not allowed: {EXPANSIONS[expansion]}.")

        try:
            stages = _pipeline(command)
        except ValueError as bad:
            raise ToolError(f"could not parse the command ({bad}) — check the quotes balance")

        stages = [parts for parts in stages if parts]
        if not stages:
            raise ToolError("give a command to run")

        for parts in stages:
            ShellTool._check_one(parts)

    @staticmethod
    def _check_one(parts: list[str]) -> None:
        """One command of a pipeline or chain: its name, and every argument."""
        if parts[0] not in ALLOWED:
            raise ToolError(f"{parts[0]!r} is not available. Allowed: {', '.join(sorted(ALLOWED))}")

        # `xargs` runs whatever it is given, so what it is given has to be checked as a command in
        # its own right — otherwise `… | xargs rm` is one word away from being allowed.
        if parts[0] == "xargs":
            inner = _xargs_command(parts[1:])
            if inner:
                ShellTool._check_one(inner)

        for part in parts[1:]:
            if part.startswith("/") or ".." in Path(part).parts:
                raise ToolError(f"{part!r} points outside the corpus; use a relative path")
            # `-i` is `sed`'s in-place flag and also `grep`'s ignore-case one, so it is refused
            # only where it writes. Everything else here is destructive whatever ran it.
            reason = FORBIDDEN_ARGUMENTS.get(part.split("=")[0])
            if reason and (part not in ("-i", "--in-place") or parts[0] == "sed"):
                raise ToolError(f"{part!r} is not allowed: {reason}.")


def _pipeline(command: str) -> list[list[str]]:
    """The commands bash would run, one list each — or a refusal if it would do more than run them.

    **Quoting decides what counts as punctuation**, which is why the command is parsed and divided in
    one pass rather than divided first. Two ordinary commands depend on it:

        grep -E "3 PT|2 PT"                     the pipe is part of a pattern
        awk '{h=$1; l=$2; if(h>l) print h-l}'   the `>` is a comparison

    `punctuation_chars` is what makes one pass enough: the lexer yields unquoted punctuation as its
    own token whether or not there are spaces around it, groups `&&` and `>>` into one, and leaves a
    quoted occurrence inside its argument.

    A token that is nothing but punctuation is bash's, not a command's. If it redirects, what follows
    it says where the stream goes, and only a destination that writes a file is refused; otherwise it
    ends one command and starts the next.
    """
    lexer = shlex.shlex(command, posix=True, punctuation_chars=PUNCTUATION)
    lexer.whitespace_split = True

    tokens = list(lexer)
    stages: list[list[str]] = [[]]
    index = 0
    while index < len(tokens):
        token = tokens[index]
        index += 1
        if not (token and all(c in PUNCTUATION for c in token)):
            stages[-1].append(token)
        elif any(c in REDIRECTS for c in token):
            # The destination is the next token, and it is named in the refusal so that the reader
            # can find it: the offending text is often `2>` rather than the bare `>` a message would
            # otherwise quote, and a command it cannot see is one it will send again unchanged.
            target = tokens[index] if index < len(tokens) else ""
            if target not in DISCARDS:
                raise ToolError(f"{token + target!r} is not allowed: {REFUSED_REDIRECT[token[0]]}.")
            index += 1
        else:
            stages.append([])
    return stages


def _expansion(command: str) -> str | None:
    """The first of `EXPANSIONS` bash would make in this command, or None.

    Read the way bash reads quotes: nothing expands inside single quotes, a backslash makes the next
    character literal, and inside double quotes `$` still expands while `~` and braces do not. A `$`
    counts only before what bash expands (see `EXPANDS_AFTER_DOLLAR`), and `$'...'` stays allowed
    unless bash could read a path in it that the checks cannot (see `_ansi_c_end`). A brace pair counts only when it lists (`{a,b}`) or
    ranges (`{a..b}`), so `xargs -I {}` stays allowed.
    """
    single = double = False
    index = 0
    while index < len(command):
        char = command[index]
        if single:
            single = char != "'"
        elif char == "\\":
            index += 1
        elif char == "'" and not double:
            single = True
        elif char == '"':
            double = not double
        elif char == "$" and not double and command[index + 1:index + 2] == '"':
            # `$"..."` is a translated string: bash drops the `$` the checks read as part of a path.
            return "$"
        elif char == "$" and not double and command[index + 1:index + 2] == "'":
            end = _ansi_c_end(command, index + 2)
            if end is None:
                return "$"
            index = end
        elif char == "$" and command[index + 1:index + 2] in EXPANDS_AFTER_DOLLAR:
            return "$"
        elif not double and char == "~" and (index == 0 or command[index - 1] in " \t|&;<>=:"):
            return "~"
        elif not double and char == "{":
            end = command.find("}", index)
            if end != -1 and ("," in command[index:end] or ".." in command[index:end]):
                return "{"
        index += 1
    return None


def _ansi_c_end(command: str, start: int) -> int | None:
    """Where the `$'...'` whose body begins at `start` closes, or None if bash could read a path in it
    that the checks, which see a `$` bash drops, cannot: an empty body, a `/` or `.`, or an escape
    that spells any character. An unclosed one runs to the end, where the parse refuses it."""
    index = start
    while index < len(command):
        if command[index] in "/.":
            return None
        if command[index] == "\\":
            if command[index + 1:index + 2] in SPELLING_ESCAPES:
                return None
            index += 2
            continue
        if command[index] == "'":
            return index if index > start else None
        index += 1
    return len(command)


def _xargs_command(arguments: list[str]) -> list[str]:
    """What `xargs` would actually run, with its own flags stepped over.

    Returns an empty list when there is nothing after the flags, which is `xargs` defaulting to
    `echo` — harmless, and not something to refuse for having no command to check.
    """
    index = 0
    while index < len(arguments):
        token = arguments[index]
        if not token.startswith("-"):
            return arguments[index:]
        # `-n 5` and `-n5` are the same flag written two ways, and only the first eats a token.
        if token in XARGS_FLAGS_WITH_VALUE:
            index += 2
        else:
            index += 1
    return []
