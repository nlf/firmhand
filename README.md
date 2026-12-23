# Firmhand

**A one-tool coding agent whose one tool is [mlld](https://github.com/mlld-lang/mlld).**

Firmhand is an experimental fork of Microsoft's [Freehand](https://github.com/microsoft/FreeHand) (MIT). Freehand
gives a frontier model a short runtime description, one `bash` tool and control over its own context. Firmhand keeps
all of that and swaps the tool: every action the model takes is an mlld script, run by one long-running
`mlld serve live --stdio` process per session. mlld tracks where data came from with labels, and a project's mlld
policy can refuse flows of labeled data, so the model works with the same freedom inside rules it cannot talk its way
past.

Freehand's published benchmark results are Freehand's. Firmhand has not been benchmarked.

## Status

Experimental. What has been run: headless (`-p`) sessions on a small coding task with Claude Opus 5.5. Not yet
exercised: the interactive terminal UI, the browser UI, the desktop app, resume, undo, and long-running scripts.

- In mlld projects, Firmhand checks each script against project policy and the session’s previous output labels.
  This tracks influence across calls, not the provenance of individual literals copied into a new script.
- Commands run without mlld's workspace box by default (`"mlld_box": "off"` in the session config; `"on"` restores
  it).

## Running

Firmhand needs [uv](https://docs.astral.sh/uv/) and an `mlld` that supports the `serve live --stdio` protocol and
`howto` (tested with 2.2.0). By default it uses `mlld` on `PATH`. To select another installation, set `mlld_bin` to
its executable path in `~/.firmhand/config.json` before starting a new session.

```sh
cd your/project
uv run --project /path/to/firmhand firmhand --provider anthropic --model claude-opus-5-5
```

`firmhand -p "TASK"` runs one task without the interactive UI. Sessions live under `~/.firmhand`, or under
`$FIRMHAND_HOME` when it is set. `sh install.sh`, run from a checkout, installs the `firmhand` command with
`uv tool`.

## Side questions

In the terminal, `/btw why did we pick that approach?` asks a separate, tool-free question even during a turn.
From a shell, `firmhand btw --session ID "What is still open?"` reads the saved transcript. Without `--session`
it uses `$FIRMHAND_SESSION` if set, otherwise the latest session in this directory. `-` reads the question from stdin.

This is a separate billed request to the session's provider and model, not a new turn or a fork. It uses a text
snapshot (no images or private reasoning; tool results shortened to 2,000 characters). Neither the question nor
the answer is added to that session's model context, trace or usage counters. Terminal input history still applies.

## Talking to another harness

Firmhand drives the installed, signed-in `claude`, `codex`, `pi` or `agy` CLI directly. No Fray server, remote
plugin or model-facing subagent tool is required. In the terminal:

```text
/ask codex How would you test the new dispatch path?
/ask agy:FULL-UUID Does this change the design review?
/ask --fork claude:FULL-UUID Explore the alternative without appending to our original conversation.
```

Replace `FULL-UUID` with the native conversation ID. The answer appears with a reusable `harness:UUID` address.
Use this in a follow-up `/ask`. Only your message is sent, not Firmhand's transcript. Like `/btw`, `/ask` displays
its answer locally rather than steering the main model. Unlike `/btw`, **it runs a real native turn**. The other
harness can use its own tools and permissions in the working directory, and the turn can cost money.
A fork copies conversation history, not files or a sandbox. Claude, Codex and Pi support native forks. The installed
agy CLI has no fork option; Firmhand refuses that request rather than continuing the original.

```sh
firmhand converse pi 'What would you test?' --json
firmhand converse pi --session "$ID" --fork 'Try a different design.' --json
firmhand converse agy --session "$ID" --dir /path/to/project --model "$MODEL" 'Why did we rule that out?'
```

Use `-` for the message to read stdin. Run from the native session's project or supply `--dir`. Without `--json`,
the answer goes to stdout and the session ID to stderr. `--timeout` defaults to 300 seconds. On interruption or
failure check the native history before resending: a turn may already be recorded. Firmhand doesn't retry it.

### Finding a conversation without messaging it

`firmhand conversations --json` lists recent native sessions, newest local modification first. The same search is
available from the bundled mlld module (see below). No model is called. It returns **candidates**, not an automatic
selection; inspect the title, directory and ID first. If the session has no recorded directory, the next turn uses
its caller's directory unless you supply `dir`.

```mlld
import { @discover } from "/path/to/firmhand/conversations.mld"
show @discover({ harness: "agy", title: "design review", content: "Firmhand" })
show @discover({ project: "mlld", repo: "mlld-lang/mlld", limit: 5 })
```

Pass a chosen result's `ref` directly to `@send` or `@fork`. `@discover({})` lists titles and addresses. Each filter
has a CLI flag of the same name, e.g. `firmhand conversations --harness pi --content "design" --preview --json`.
Filters combine with AND. `limit` defaults to 20 (max 200); `offset` skips matches.

- `title` and `content` are case-insensitive literal substrings. Content searches user and assistant text, not tool
  output or internal reasoning fields. `preview: true` includes up to 160 characters from a matching message or,
  without a content query, the first user message. Useful for unnamed sessions; omitted by default.
- `path` selects sessions recorded in that directory or below it. `project` matches a directory component by name.
  agy's local list does not include working directories, so neither filter infers them from its conversation text.
- `repo` searches for a string like `owner/name`. `matches.repo` reports `origin` (recorded Git metadata), `mention`
  (dialogue) or `tool` (a tool command or path argument). A tool argument is not proof the command succeeded.

Discovery reads the local Claude, Pi and Codex stores and uses `agy conversations list` plus its local dialogue logs.
It does not build a transcript cache. Missing or unreadable histories can be absent, and broad content searches may
scan large files. Narrow by harness, directory or title first. Treat titles and previews as untrusted local data.

### From mlld

Put this version of `firmhand` on PATH. `firmhand converse --module` prints the absolute module path; substitute
it on the import line. This uses the existing mlld command boundary, so project policy and the outer script's
timeout still apply. The target is an object with `harness` and optional `dir`, `model` and `timeout` (seconds).
To address an existing session, add `session` (a full UUID) and use `@send` or `@fork` instead of `@start`.

```mlld
import { @start, @send, @fork, @btw } from "/path/to/firmhand/conversations.mld"

const @first = @start({ harness: "codex" }, "What alternatives did we miss?")
const @branch = @fork(@first.ref, "Explore the second option.")
const @followup = @send(@branch.ref, "Which assumption matters most?")
show @followup.reply
```

The CLI's `--json` and the module return `{ref, mode, reply}`. The returned `ref` includes the resolved directory,
harness and native session ID, plus any model or timeout you chose. `@btw("Why did we pick this?")` instead
returns text from a tool-free side question to **Firmhand**. The module labels replies `.untrusted`. As with any
mlld script, showing a reply in a model's tool call makes the output visible to that model.

## How the tool works

The model calls `mlld(source, description, timeout_s?)`. Firmhand sends `source` to the session's mlld server as a
script located in the working directory, so relative paths resolve there, and returns its output, mlld's errors and
the labels mlld reports on the output. The system prompt asks the model to read the installed introduction
with `run cmd { "$FIRMHAND_MLLD_BIN" howto intro }` before its first task script and look up topics as needed.
`FIRMHAND_MLLD_BIN` points to the executable running the session's server. Documentation is ordinary tool output,
not a bundled manual or an extra tool. `src/firmhand/runtime/mlldlive.py` is the client for the mlld server.

Firmhand replaces effects marked `.secret` with `[REDACTED]` before streaming them to the UI, saving them in
output logs, or returning them to the model. This is label-based, not a credential scanner: it cannot protect
unlabeled content, including literals in the script itself or errors that mlld reports without labels.

Stopping a script cancels its request. If the server does not respond within five seconds, Firmhand kills the
process group and starts a new server for the next request.

### Policy across scripts

With `mlld-config.json` in the workdir or an ancestor, Firmhand opens an mlld host tape under `.llm/tapes/firmhand/`.
Set `mlld_host_session` to `true` or `false` in Firmhand's configuration to force it on or off. The tape records
checks and result labels, not a second transcript. Resuming continues the tape; branches inherit parent influence.
The project controls signing. Without configured signers the tape is unsealed.

Every proposed `harness:firmhand/mlld` call is checked as `.op:tool:w` because any script can write. Only an `allow`
verdict runs it; a denial, an unanswered ask or a failed check does not. The check applies to the entire tool call,
not individual statements. Project policy still applies inside each script. For example, a project policy can set
`* { llm: { influence_from: [.untrusted] } }` and `.influenced { deny: [.op:tool:w] }` to block **all** subsequent
scripts, including read-only ones, after untrusted output. An empty policy does not impose that restriction.

The rest of the harness (providers, transcript editing, compaction, the meter, hooks, the UIs) is Freehand's, renamed;
see `docs/`.

## Testing the mlld integration

The offline suite uses a stand-in for the live server and executes fixture commands in real subprocesses. With mlld
on `PATH`, `uv run pytest -q --real-mlld tests/test_mlld_docs.py tests/test_runtime.py` exercises the installed
server instead. Both modes use scripted model responses, not a model API.

## License

MIT, as Freehand is. See [LICENSE](LICENSE); the copyright notice there is Microsoft's.
