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
