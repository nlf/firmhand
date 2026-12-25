# Firmhand agent

From the repository root, with Python 3.10+ and mlld on PATH (or set `FIRMHAND_MLLD_BIN`). Use a build
with `host_session.author` support, tested with mlld `35dfd416` (older 2.2 builds lack it):

```sh
uv run firmhand --check
uv run firmhand --chat
uv run firmhand -p "Read README.md and summarize this project."
uv run firmhand --sessions
uv run firmhand --resume SESSION -p "Explain the installation steps."
```

`firmhand "message"` submits a literal first prompt to the TUI. `firmhand check` runs the native agent against
the configured provider in a disposable workspace. It is a live diagnostic, unlike `--check`.

`--check` verifies provider configuration and runs a constant expression through mlld's model-authored live
protocol in an isolated temporary directory, without calling a provider. `-p`, `--chat` and `--tui` use the
configured provider and run scripts in the current directory.
Run the launcher from a trusted installation. To work in another folder, invoke it by absolute path from there.

The launcher composes a `SessionHost` for locks, local files, hooks and script execution. Neither live runs nor
forks construct the Python `Agent`. The mlld loop drives provider calls; the workspace adapter checks project
policy and passes scripts to a separate mlld process without provider credentials.

For the full-screen client, use the project's existing prompt_toolkit and Rich dependencies:

```sh
uv run firmhand
uv run firmhand --resume SESSION
```

`uv run firmhand` defaults to `--tui`, which requires a POSIX terminal. It uses the same persistent mlld chat, steering,
login checks and tape as `--chat`. `--resume SESSION` shows the verified history before the first prompt.
Scrollback keeps earlier messages and script descriptions even when a context edit removed them. A marker identifies the
turn that saved each edit. Browsing and quitting does not append a turn, rerun tools or call the model.
The session ID is printed on exit. Input recall is in memory only.

When starting a new chat in a folder with project instructions or skills, the TUI asks once whether to include
those files. The decision is saved under `projects` in `config.json`. Without an explicit yes, headless
runs omit these files and warn on stderr. This setting controls context, not permission to execute scripts.

These TUI commands are local. They never add a prompt or steer a running batch:

- `/quit` (or `/exit`) closes the terminal client. `/resume` opens `/sessions`.
- `/skills` lists available skills. `/mcp` lists configured server names without starting them.
- Unrecognized slash commands remain in the composer for correction instead of being sent to the model.

- `/help` lists the available commands and keys. `/status` shows the model, credential type, context usage,
  activity and session path. `/usage` shows cumulative token counts and cost when known.
- `/copy` copies the latest assistant reply. `/copy 2` copies the previous one. `/copy code` or `/copy code 2`
  copies a fenced code block from that reply, offering a picker if there are several.
- Between prompts, `/export` saves `firmhand-SESSION.html` in the working directory. `/export notes.md` writes
  Markdown instead. Use a new filename; existing files are never overwritten. Both formats include **full tape
  history**, including messages removed from working context, image snapshots, scripts and their visible results.
  Protected results remain withheld. Review the file before sharing it.

Display and input settings take effect immediately and persist in `~/.firmhand/config.json`:

- `/theme` opens the palette picker. `/theme light` and `/theme dark` set a palette. `/theme auto` refreshes
  the background colour and follows terminal appearance reports where supported.
- `/vim` and `/mouse` toggle Vim editing and mouse capture. Both also accept `on` and `off`. In Vim insert
  mode, Esc enters normal mode; press `i` to type again. With mouse capture off, PgUp and PgDn still scroll.
- `/thinking` opens the reasoning summary picker. `/thinking full` displays available provider summaries on
  subsequent replies and when reopening saved history. `titles` (the default) and `off` leave summaries out of
  interactive scrollback. This does not change reasoning effort or add summaries to `/copy` or `/export`.

Between prompts, change the model without starting a new session:

- `/model` or **Alt-P** opens the model picker. Type to filter or enter an unlisted ID. The list comes from saved
  choices, local metadata and bundled model names, not a live availability check. `/model ID` selects directly.
- `/effort` lists reasoning levels for the selected model. `/effort high` selects one directly.
- `/provider` lists the four provider adapters. `/provider anthropic claude-opus-4-8` selects both at once.
  The destination must already be configured or have a standard endpoint and available login or key.
  Confirm a change of provider, endpoint or account before sending existing context. Cancel is the default.

The next prompt starts a fresh driver with the same session, working messages, tool results and cumulative usage.
No model request is made by a picker. Model or account changes omit earlier private reasoning and signatures from
working context, not from the original tape. Effort-only changes retain that context. Local commands cannot steer
an active batch and do not write global defaults.

Between prompts, use these local commands to change conversations:

- `/sessions` lists sessions for this workspace, newest activity first. Choose with ↑/↓ and Enter, or Esc to cancel.
- `/rename Project review` changes the current title without adding a turn. New sessions use the first line of
  the first prompt, clipped to 80 characters. Titles are saved in local session metadata and shown by `--sessions`.
  Older untitled sessions appear by ID. Forks copy the title with a `(branch)` suffix and can be renamed separately.
- `/new` opens a blank chat. It creates a session only when you send the first prompt.
- `/fork` opens an independent copy through the latest completed turn. `/fork 3` copies through turn 3.
  Turn numbers count model responses, including tool batches. Forking never rewinds workspace files.

Switching clears input recall. The same workspace and account checks apply as for `--resume`; an initial
`--allow-account-change` does not apply to another selection. These commands never steer an active batch.

Completed scripts share a summary, for example `Ran 4 mlld scripts · 1–4 · 1 failed: 3`. The latest group lists
script descriptions and durations until a new group starts. **Ctrl-O** toggles the latest list; `/tool 1-4`
toggles a specific group. The activity line names the running script and keeps its name while awaiting the model.

**Alt-O** or `/tool` opens a viewer for the latest script. `/tool 3` opens script 3 without moving scrollback.
Browse with ← and →, scroll with ↑ and ↓ or PgUp and PgDn, copy with `y`, and close with Esc.
Entries show the result returned to the model, including any truncation, not a raw log. Secret results remain
withheld. Resumed sessions use recorded source and results, never the current workspace. The controls are local
and work during a batch without steering it.

Type `/context` to inspect a local snapshot of the working transcript, including harness notes and a preview of
any pending edits. It is not the full provider request. Calls, results, reasoning and images appear as placeholders.
Esc returns to scrollback. Open `/context` again for a new snapshot. This command is local to the TUI: it never
steers a batch or sends a message. In `--chat` and `-p` the same text remains an ordinary prompt.

- Enter sends a message, or steers at the next tool boundary while busy. Up on an empty draft takes back a
  pending message until the agent reads it. Esc then Enter or Ctrl-J inserts a newline.
- `!command` runs in your local shell in the workspace. The command, combined output and exit status go to the
  model with your next prompt, or steer at the next tool boundary while busy. Running it alone does not start a
  model turn. Unsent output is discarded when you leave the chat.
- `!!command` runs locally without sharing the command or output, saving it in the session, or adding it to prompt
  history. Both forms run with your own shell permissions, not in the model sandbox. Esc or Ctrl-C stops the shell
  without sharing partial output or interrupting a running model tool. Ctrl-O shows more output. Start with a
  space to send a literal `!` prompt. Shell shortcuts are TUI-only; `--chat` and `-p` treat them as text.
- Type `/` for local commands, `@` to complete a workspace path, or `?` on an empty draft for shortcuts.
- Ctrl-F searches scrollback. Ctrl-G opens the draft in your editor. Esc stops the current turn while busy.
- Paste multiple lines as one draft in terminals supporting bracketed paste. Up recalls earlier prompts.
- Ctrl-V pastes a clipboard image. Drop an image file or select it from `@` completion to insert an `[Image #N]`
  placeholder. Backspace or Delete removes the whole placeholder. A local image path in a message also attaches
  the file; quote paths with spaces. Up recalls submitted file paths but not clipboard images.
- Attach up to eight PNG, JPEG, GIF or WebP images per message, including when steering. The editor accepts files
  up to 20 MB and resizes large images to fit the configured budget (at most 4 MB each). Submitted snapshots stay
  with the session across resume, forks and provider changes. `--chat` and `-p` treat paths as ordinary text.
- PgUp/PgDn scroll through messages. End returns to the latest message.
- Ctrl-C clears an idle draft or interrupts work. Pending messages are discarded on interruption; send a fresh
  prompt to continue from a checkpoint. Ctrl-D at an empty idle prompt quits.

`--chat` reads one prompt per line until EOF (Ctrl-D) or Ctrl-C at the prompt. Blank lines are ignored. It also
accepts `--resume SESSION` and `--allow-account-change`. The launcher prints each answer to stdout immediately
after its checkpoint. `loop.mld` waits for follow-ups using native `match ask` over live stdio (24-hour idle
limit). With host modules this is the only question. Older builds also use fixed receipt questions. The
launcher never answers guard or policy reviews. Ordinary follow-ups send only the new text and context delta.
Edits replace context; restarting uses the tape. A provider error
ends the run. Only credential refresh or changing model settings restarts the driver between prompts.

In an interactive POSIX terminal, **Enter steers**: type a new message while the agent works. A running script
finishes, but remaining calls in that batch are marked not started. If you send a message while the model is
responding, its request finishes before the agent checks for input, so it can skip the entire proposed batch.
Messages arrive in order before the next model request. Piped lines remain separate prompts.

Ctrl-C during a request or tool stops work. Interactive `--chat` prompts again if a checkpoint exists; enter a
new message to continue or Ctrl-D to exit with status 130. `-p` and piped chat exit immediately with status 130
without consuming another prompt. An interrupted script may already have changed files.
Inspect the workspace before continuing. During a tool batch, Ctrl-C checkpoints results already returned, marks
an in-flight call interrupted and lists later calls as not started. `--resume` sends these outcomes alongside your
next prompt; it never retries the batch. Interrupting a model request before any reply leaves the previous
checkpoint unchanged.

If the launcher is killed mid-batch, `--resume` reconstructs it from native tape events before accepting a new
prompt. A recorded dispatch without a result has an **unknown outcome**: the script might still be running.
Check the workspace and running processes before resuming. A call with no dispatch is marked not started.
`--history` and `--fork` see only completed checkpoints until `--resume` saves the recovered turn. A session
that stopped before its first reply or batch record has no turn to recover.

## Providers

Run `uv run firmhand` to set up a missing login. Between prompts:

- `/login` offers ChatGPT browser sign-in (including another account), API keys, a local Chat Completions server,
  and the official Copilot SDK. Pick a service to set the default. Enter keys only in the masked field.
- `/accounts` selects a saved ChatGPT account or connection. Changing the default does not authorize sending
  existing conversation history to another account: confirm that transfer separately before the next prompt.
- `/logout` asks which credential to remove and requires confirmation. Environment variables are not removed.

Firmhand uses `~/.firmhand` for settings, sign-ins, saved keys, project trust and sessions. `FIRMHAND_HOME`
overrides that whole directory. All clients using the same home share the active account and refresh lock.
**Do not copy auth.json**: refresh tokens rotate. The default is ChatGPT with no automatic API-key fallback.

Only sessions with mlld history tapes can be resumed by this launcher. Older Python sessions are left alone.
Nothing is automatically copied from `~/.firmhand-next`. To inspect a previous tape offline, run
`FIRMHAND_HOME="$HOME/.firmhand-next" firmhand --history SESSION`.

From the CLI, `uv run firmhand login`, `uv run firmhand login openai --default`, `uv run firmhand status` and
`uv run firmhand logout openai` manage the same credentials. `--default` sets the provider for new sessions.
Use `login --help` for supported presets. Vertex AI's Google Cloud authentication is not supported by the mlld
transport. `--check`, `--chat` and `-p` never open interactive setup.

To configure a connection manually in `~/.firmhand/config.json`, choose **one** of these examples and set a
`model` available to that account:

```json
{"provider": "openai-responses", "auth": "api_key", "api_key_env": "OPENAI_API_KEY", "model": "gpt-5"}
```

```json
{"provider": "openai-chat", "api_base": "https://openrouter.ai/api/v1", "api_key_env": "OPENROUTER_API_KEY",
 "model": "openai/gpt-5"}
```

```json
{"provider": "anthropic", "api_key_env": "ANTHROPIC_API_KEY", "model": "claude-sonnet-4-6"}
```

```json
{"provider": "copilot", "model": "gpt-5"}
```

`api_key_env` names a variable, **not the key**. The launcher checks the environment and then Firmhand's original
credential store. HTTP destinations require HTTPS except `localhost` and `127.0.0.1`. A compatible local server can
use `openai-chat`, `"auth": "none"` and an `api_base` such as `http://127.0.0.1:8080/v1`. For Gemini, use
`openai-chat`, `https://generativelanguage.googleapis.com/v1beta/openai` and `GEMINI_API_KEY`. Use `stream: false`
for providers returning a JSON response. ChatGPT subscriptions always request SSE. `--check` validates local
configuration, not provider access. Copilot requires Python 3.11+, the `copilot` extra and the original SDK sign-in
(`uv run --extra copilot firmhand login copilot`, then `uv run --extra copilot firmhand`). Its SDK handles auth
and organization policy, not tool execution. It does not use a custom endpoint or an API key.

Use `--provider`, `--model` and `--effort` with the TUI, `--chat` or `-p`. For example:

    uv run firmhand --model gpt-6.1-sol --effort high
    uv run firmhand --resume SESSION --provider anthropic --model claude-opus-4-8 --allow-account-change

The editable transcript stays in Responses item format. Checkpoints remember the model and effort, not credentials
or endpoints. Resume with the same connection (repeat `--provider` if it was an override) to restore those choices.
Changing provider, endpoint, gateway account or credential requires `--allow-account-change` for that resume only.
The gateway check uses the first matching account prefix for the selected model, not the whole account map.
Older gateway checkpoints need confirmation once because their tags did not include the account.
The new connection uses its own model defaults unless overridden. A saved session cannot redirect credentials.

## Implementation

- `hosted-agent.mld`, `agent.mld` and `workspace.mld` share `loop.mld`, which owns the live conversation and
  decides which calls to dispatch and whether to continue. Only `workspace.mld` registers a native tool with
  the mlld harness.
- With mlld #719 the terminal and headless driver bind `@firmhand/driver` to the `hosted-agent.mld` execute
  request only. `pause(seconds)`, `repair(reason)`, `sdk_request(body)`, `workspace(intent)`, `save_result(packet)`,
  `turn_facts(turn)` and `commit(plan)` use `host:call` and `host:result` with untrusted results. The host
  accepts SDK calls only on a Copilot connection.
  One-shot UI requests cannot pause, repair context or dispatch tools.
  Workspace scripts run in a separate process without these bindings.
  An empty, tape-free request checks support before execution. Older builds use the `agent.mld` state and
  fixed-question adapter; a failed agent execution is never replayed to switch protocols.
- `settings.mld` restores model choices and reconciles reasoning effort on startup, switches and resume. Explicit
  levels must be supported; saved or configured levels use the nearest offered level, preferring higher on ties.
  It builds driver settings from model options, pricing and host session facts. The host supplies catalog levels
  and keeps credentials, endpoint selection and sandbox configuration out of the selection calls.
- `providers/transport.mld` handles HTTP requests with host-scoped key injection. `providers/chat.mld` and
  `providers/chat_options.mld` handle Chat Completions, tool-call fragments, reasoning controls and vendor
  signatures. `providers/anthropic.mld` handles Messages, signed thinking, tool blocks and prompt caching.
  `providers/copilot.mld` builds the history events for the official SDK, joins reply chunks, deduplicates tool
  requests and translates finish reasons and usage. The host checks the account and organization policy, owns the
  disposable SDK session and withholds filtered output and private event fields before returning the chunks.
- `providers/openai.mld` builds Responses requests using the tool schema in `tools.mld`, calls the Responses API with a
  host-scoped secret, assembles SSE events, and extracts transcript items, answer text and tool calls.
- `providers/sse.mld` handles incremental events for ChatGPT subscriptions, Responses, Chat Completions and
  Anthropic Messages with `@http.stream` (tested on mlld `bc9aea9901`). Chat reads through `[DONE]` or clean EOF
  for trailing usage. Messages assembles signed thinking, text and tool input one block at a time. It requires
  a stop reason and `message_stop` before dispatch. The TUI shows live activity and an approximate token count.
  Only phases and character counts cross the bridge before acceptance: the terminal never prints provisional
  text or arguments, because a late refusal discards the whole reply. `stream_idle_timeout_ms` defaults to
  300000. The 5 MiB response cap still applies. Older interpreters without `@http.stream` and connections
  configured with `stream: false` use buffered HTTP.
- `response.mld` plans the batch for every provider, including empty retries, commentary, final replies and journal
  entries. A refusal stops the turn before dispatch. Only accounting, checkpoint metadata and a discarded block count
  reach the host, never the refused output, summaries or raw refusal details.
- `retry.mld` parses `Retry-After` (seconds or HTTP date) and calculates the next delay and retry counters.
  Providers classify errors. The shared loop emits a `retry` event with the delay and sanitized status for the TUI.
- `tools.mld` parses strict JSON and checks the tool name, source and timeout. A rejected call gets an error result
  in its original position without starting a workspace script.
- `results.mld` truncates the visible output by Unicode code point and adds status and labels. It builds the
  transcript item, failure flag and corresponding tape record for each completed, rejected, skipped or interrupted
  call. Both launchers do this in the running agent. The hosted runner withholds protected output before
  returning execution facts and supplies only bounded windows of large logs.
- `usage.mld` tracks tokens, cumulative cost and model latency, and builds each model-call journal entry.
  The host supplies the saved cost and latency when starting or refreshing the driver, timestamps journal entries
  and persists them locally. Tape checkpoints keep only per-call tokens, token totals and the unrounded call cost.
- `transcript.mld` constructs user items for live, recorded and replayed submissions. It plans turn transitions,
  builds developer messages and chooses between incremental updates and replacements for the live loop and tape.
- `edits.mld` merges the unsaved tail, estimates edited context size, distinguishes viewing images from rewriting
  messages, and plans missing result repairs on resume. It decides when to capture, extend or clear the rollback
  buffer and when the tape still needs a replacement after the provider accepts an edit. The host keeps the buffer
  local, passes only flags to the transition planner, and blocks fallback transfers between accounts. It also validates
  the file, masks withheld results before the merge, inspects image headers and freezes image paths on disk.
- `titles.mld` names a session from its original first prompt, before shared context is added. It clips local
  renames and branch titles by Unicode code point, reserving room for a single branch suffix.
- `history.mld` prepares the state for resuming or branching a session. It restores usage counters, separates
  any unsaved tool batch from the editable prefix, and tells the terminal the last completed turn it can fork.
  A branch gets its own title and counters through the chosen turn, with cost rounded after summing. It references
  the original tape key, even when branching from another branch.
  Python checks the workspace, lock, account and saved turn before applying a resume or writing a repair.
- `recording.mld` constructs user, assistant, tool and checkpoint records for `history.mld` to replay.
  The history adapter withholds protected values before calling the packaged module with `noEffects` in the
  credential-free history process. Only the host writes the returned batch, in one `tape:record` operation.
- The host driver mirrors the transcript to disk, records the journal and handles OAuth, images and workspace execution.
  The trusted driver and workspace use separate live processes. Only the driver gets the access credential.
  The tool process uses the workspace box, core environment and existing project policy checks. This is not isolation
  from all files readable by your account. The driver requests no run tape.

The hosted runner still uses live `process` to capture stderr and output before errors. Native `@mlld/run`
currently loses those effects ([mlld #726](https://github.com/mlld-lang/mlld/issues/726)). Replaying a script
for missing diagnostics could repeat writes.

In an mlld project, the normal write gate and the workspace script share a file-backed policy session.
The host closes its handle before a model-authored launch and reopens it to record the result labels.
mlld writes native run records under the project’s `.llm/tapes/firmhand/`; these may contain commands and
outputs. Keep them private and preserve them for resumes and forks. Previous classification-only policy
records migrate on first use. A missing or invalid policy tape stops execution; an unsupported launcher is
never retried as human-authored. Outside projects the existing standalone mode still applies.

`transcript.json` is editable working context, not a deletion mechanism. A separate, credential-free mlld process
records the session under `.llm/tapes/history/` in the session directory, never the workspace. It records the initial
user message, accepted assistant items, calls and results, and a `firmhand.context` checkpoint with usage and notes
for each completed turn. The assistant and its first checkpoint are written atomically.
Before tool execution, `firmhand.batch` saves the turn, ordered call IDs, account
fingerprint and usage. An edit adds a replacement checkpoint instead of rewriting prior events. For an image attachment,
`firmhand.images` records the snapshot references atomically with the user message. The bytes stay in the session
image directory, not in the tape or journal. Refused output is not recorded. Tool results marked secret are withheld
from the tape, transcript, terminal and subsequent requests.
The tape is local and unsigned by default; treat it as private, untrusted data. Keep the entire session together.
This tape is independent of workspace policy checks. A history write failure stops the run.

To recover the working context as of a completed turn, use the session directory name from
`~/.firmhand/sessions/` (omit `--turn` for the last completed turn):

```sh
uv run firmhand --history SESSION --turn 1 > recovered.json
```

This is offline. `history.mld` reads the native tape and returns `{turn, items}` without loading or modifying
`transcript.json`, using login credentials, calling a model or rerunning tools. Only turns with a completed
checkpoint can be recovered. To see something removed by an edit, select a turn from before that edit.

To continue from an earlier turn, fork the conversation offline. The command prints a new session ID:

```sh
uv run firmhand --fork SESSION --turn 3
uv run firmhand --resume NEW_SESSION -p "Try another approach."
```

Omit `--turn` to fork the latest checkpoint. `history.mld` uses native tape `.fork()` to copy the prefix,
including earlier turns and edits. The new session starts with the usage through that turn, a fresh cache ID,
and a separate transcript. It keeps the original working directory, image snapshots and workspace policy ancestry.
The policy history, unlike the conversation, is **not** rolled back. The original session remains usable.

**TODO:** Revisit workspace snapshots and file restoration in a future release. For now, rewind is conversation-only.
It leaves workspace files untouched, even when they differ from what the earlier conversation describes.

Each hosted turn starts with a `batch` event containing usage, model output and ordered call IDs. For tools,
`loop.mld` includes the assistant and pending checkpoint together. The host verifies them against the batch,
fills in the local account tag and any redacted snapshot, and records both before the first dispatch. A refusal
has only a context checkpoint, with no assistant record. `dispatch.mld` calls `workspace` with slot zero to check for
steering and interruption, then sends one validated script, validation error or skip reason per numbered slot.
The host checks turn, sequence number and call ID before executing. `workspace` returns execution facts;
the shared mlld dispatch loop builds the transcript item, UI event and tape record. `save_result` persists that
slot and returns steering and interruption flags. Until that save succeeds the host rejects further dispatches
and commits. Neither script text nor tool output travels through chat input. Every accepted turn, even a
tool-free final answer, calls `turn_facts(turn)` once after all slots have returned. The host checks for edits
and returns only edit flags, notices, status counters and interruption state. The running agent uses `turn.mld`
to plan the final records, context update and next action. `commit(plan)` validates the records, fills in the
account tag and any redacted replacement and rollback snapshots, then saves before acknowledging the turn. For a
continuation, the callback returns a context delta or replacement and any steering. For a chat follow-up, the
host sends the context update separately with the next message so it can include edits made while waiting.

For Anthropic tool batches, `keepalive.mld` plans and bills refreshes of a live five-minute cache.
Terminal and standalone keep the request in the interpreter and run `warm.mld` alongside the tool.
Streaming hosts keep the request in memory, recheck the account at each timer tick that triggers a read,
and use the same mlld policy and billing for native HTTP and SDK requests. The workspace never receives
the request. Only a non-streaming `max_tokens: 0` copy goes back to the original endpoint.
`cache_keepalive_s` defaults to 240 seconds from request start (0 or null disables it);
`cache_keepalive_max` caps reads per command. Paid refreshes count toward session usage and `max_cost_usd`,
not turns or context size. Refreshes stop on expiry, failure, a partial hit or exhausted savings. The tool has
its own timeout; an in-flight native refresh has a separate one-second timeout. The result checkpoint includes
refresh costs, and `log/journal.jsonl` gets a `cache_keepalive` entry with no request or response content.

mlld validation warns about conditional state writes here. The bridge handles untrusted data, not trusted assertions.

The launcher prints the session ID on stderr. `firmhand sessions` and `firmhand --sessions` (JSON) read the same
local metadata in `~/.firmhand/sessions` without a login or conversation text, newest first. Use
`firmhand sessions --all` to include other folders, `firmhand sessions export ID` for the full tape history, or
`firmhand sessions rm ID` to delete an mlld session. Run `--resume SESSION -p "..."` from the original directory to
continue the latest completed turn. Resume verifies the tape, restores context (even without `transcript.json`),
accepts edits to the working copy, and keeps the same cache ID, cumulative usage and turn numbering. It does not
rerun tools or restore files. Keep the session metadata and image snapshots alongside the tape.

If the active provider account differs from the last completed turn, resume stops before sending any context.
To intentionally share this conversation with the active account, use:

```sh
uv run firmhand --resume SESSION --allow-account-change -p "Continue."
```

The override applies to this invocation only. Each completed turn records a tape-specific fingerprint of the
account, not the login identifier or credentials. A fork checks the account at its selected turn. Older sessions
without a fingerprint need the flag once, until a turn completes. A login change during a run cannot be authorized
with this flag. Offline history, listing and forking still need no login.

A session's `config.json` can set `max_turns` to limit completed model turns per prompt and `max_cost_usd` to
stop further requests once cumulative recorded spend reaches the cap. Failed attempts do not consume a turn.
Cost is checked between requests, not predicted in advance. A configured `post_turn` hook runs once per user
prompt, not once per tool or retry.

On a failed turn the TUI shows the error and waits for fresh input. It does not resubmit queued steering or rerun
completed tools. Headless runs still return a nonzero status. Provider diagnostics include failure categories,
HTTP status and recognized protocol codes, never arbitrary error bodies.

A completed reply without text or calls
gets up to two retries, counting usage but not adding blank messages. Refusals and interrupted streams stop immediately.
Before a ChatGPT request enters the five-minute expiry margin, or on HTTP 401 or an explicit invalid/expired
access token code on HTTP 400, mlld can request one credential refresh per prompt. Other 400s do not rotate
credentials. The host checks for an account change, reuses an already rotated login or refreshes it, and starts
a fresh driver with the saved transcript, token totals and retry counters.
This does not rerun completed tools. There is no automatic compaction.

Each submission, merge, repair and accepted reply carries its own edit transition. Accepting a reply clears
the rollback buffer, but does not consume a replacement still due on tape. Hosted merge and repair run in the
uncredentialed history interpreter. Only the repaired context, not the fallback buffer, goes to the live loop.

When a provider rejects a pending transcript edit, mlld can retry with the unedited context, keeping completed
calls, results and subsequent user input. A checkpoint containing an unconfirmed edit also saves its redacted
fallback for same-account recovery. Transferring a session never sends that hidden fallback to a different account.
Image validation failures can replace image parts with rejection markers in working context. Original snapshot
references remain on tape. Repairs retry only a changed request and keep raw
provider errors out of the session. A successful retry checkpoints the repaired context.

Transient network and 5xx failures allow `request_max_retries` (default 4); HTTP 408/409, temporary rate limits
and explicit transient stream errors allow `stream_max_retries` (default 5). These counters apply to one model
request. An unclassified 429 needs `Retry-After` to qualify.
Subscription exhaustion, quota and context errors are terminal even with retry advice. Without server advice,
waits start at 0.2 seconds and double with ±10% jitter. `retry_budget_s` optionally caps cumulative waits for
that request. Ctrl-C cancels a wait. Failed attempts do not add transcript items, turns or token charges.

Run `uv run pytest -q --real-mlld tests/agent` with mlld installed. Tests compare requests, replies and tool arguments
against Python reference behavior using loopback fake providers and a mocked Copilot bridge.


### Streaming clients

Web, desktop and ACP run `stream-loop.mld` through `host.stream.StreamingClient`. The client keeps its original
editable, provider-shaped history and branch/rewind format, not a terminal tape. The live interpreter is required
for these clients too. It runs from the pinned agent project, distinct from the workspace script runner. For local
tests the workspace runner can be a fake, but the loop itself needs the real interpreter.

`edits.mld` merges changes to the working transcript and selects when to capture or retain a rollback buffer.
The host stores the unedited prefix and completed batch in `.state/transcript.last_good.json`, extending it with
new submissions until the provider accepts the edit. Rejection after a restart restores those results and messages
without replaying tools. On restart, a changed working file goes through the same merger as a live edit,
including for a bare array of items. Branch and rewind locate the selected message in both copies before
changing either one. Only matching positions and counts go to the cut planner; the rollback buffer is not
part of the streaming exchange.

Web, desktop and ACP pin the provider, endpoint, gateway account and sign-in to a session-scoped
fingerprint. A changed destination (including a replaced API key), or an older conversation without a pin,
requires confirmation before the next submission. The web composer keeps a cancelled draft; ACP uses
`session/request_permission` with one-time choices. Approval is bound to the destination and working file,
checked again under the session lock. Only the current transcript transfers, never the rollback copy.
Journal-based titles and suggestions cannot follow a transfer, since the journal can contain removed text.
Switching models on the same account or refreshing a subscription token needs no confirmation.

With host modules, `hosted-stream.mld` binds only `@firmhand/stream.exchange(action)` for one execution. Results
are untrusted. Older builds use `stream.mld` with state and a fixed receipt question for the same operations.
After accepting a response, `stream-loop.mld` uses the same `dispatch.mld` batch loop as terminal and standalone.
The streaming adapter maps each workspace slot to a `tool` operation and each save to a `result` operation.
Only validated arguments or an error cross the first boundary; only the formatted item crosses the second.
Both acknowledgements must match the turn, position and provider call ID before another script can start or
the checkpoint can be committed. The last result (or accept for a reply
without tools) returns status facts after the host checks for transcript edits. The loop formats the status line
and waits for a matching turn acknowledgement before making another request. `StreamTurn` validates each operation
against the open response, and streams deltas directly to the UI before acknowledging the request. This keeps
partial answers and cancellation working without sending credentials, raw streams or image bytes through the callback.
On interpreters with host modules, `display.mld` reads Responses, Chat Completions and Anthropic Messages
HTTP streams with the same native reducers as the terminal. Each POST runs in a separate, tape-free interpreter
with a secret scoped to the validated endpoint. Only text, provider summaries and block boundaries go to the UI;
private tool fragments count as activity but are not displayed. Stopping a reply keeps the text already shown.
A late refusal cannot retract displayed deltas, but discards the response before tool dispatch. The native 5 MiB
response cap applies. Older interpreters, WebSocket steering, Vertex and non-streaming HTTP requests keep their
previous transports. Copilot emits progress only until the SDK's final managed-policy check succeeds. The host
delivers the joined answer once after mlld validates the message chunks; no provisional text enters the UI.
Both loops share the completion/blank-response planner, tool validation and timeout selection, status formatting,
context construction, retry pacing and route decision. `stream-retry.mld` selects retries from sanitized failure
facts. Each retry or recovery references the failed attempt; it cannot restage a turn or run a tool. Request
retries reuse credentials, whereas stream retries reset the request count. After request exhaustion, lost
connections can wait for the network (5, 10, 20, 40, then 60 seconds), subject to the configured wait budget.
WebSocket streams can fall back once to HTTPS. When retries stop, mlld selects a terminal status and orders
applicable repairs (restore an edit, pair missing results, strip images or strip reasoning). The host performs
at most one successful repair in the provider-shaped history. A new turn requires a matching acknowledgement.
The client owns credentials, cancellable waits and local diagnostics.
Neither loop requests automatic summaries. A context overflow ends the turn with `context_full` and leaves
history available for inspection and editing, even when an older session enabled compaction.
Titles and suggestions use an isolated, tool-free invocation of the native provider loop with no session or tape.

## Direct headless mode

With mlld alone, run `mlld agent/agent.mld --task "Explain recursion" --config /absolute/path/to/direct.json`.
Supply a trusted JSON file with `--config`, or create `~/.firmhand/direct.json`. This is deliberately separate
from subscription settings: direct mode does not read account state or switch to API billing implicitly.

- `{"auth":"api_key"}` uses OpenAI Responses. Add `"provider":"openai-chat"` and a `"model"` for Chat Completions.
  Both use `OPENAI_API_KEY` and the official OpenAI endpoint only.
- `{"auth":"api_key","provider":"anthropic"}` uses Messages with `ANTHROPIC_API_KEY` at the official endpoint.
- `{"auth":"none","api_base":"https://example.org/v1"}` uses an unkeyed endpoint. Set `provider` as above to
  select its wire format. The interpreter's private-host policy still applies.

`--model` and `--effort` override the file. Plain file invocation does not load project instructions or session
files. Use the standalone workspace launcher below or `firmhand -p` for project context.

Direct mode shares the hosted request and stream retry budgets. Waits use mlld pacing. A failed attempt adds
no usage, whereas an empty completion counts toward usage and stops after three consecutive blanks.

For a scripted conversation, supply a nonempty JSON array of prompts instead of `--task`:

```sh
printf '%s\n' '["Explain recursion", "Give an example"]' | mlld agent/agent.mld --conversation
```

All prompts are validated first. The agent keeps context in memory and sends each follow-up only after the
previous prompt has a final answer. On completion `answers` lists the replies in order and `answer` is the last.

The same loop returns JSON with `status`, `answer`, `usage` and `balance` for a completed reply. Check `status`:
`requires_workspace` means the plain file invocation validated a proposed tool batch but did **not** execute it.

### Standalone workspace execution

With a build including [mlld #719](https://github.com/mlld-lang/mlld/pull/719) (tested at `a7713618cf`),
use the POSIX launcher from the directory where you want scripts to run:

```sh
sh /absolute/path/to/agent/direct.sh --task "Read README.md and summarize this repository."
```

This **executes model-authored scripts**. Use a trusted installation and a `direct.json` as above.
The same `--config`, `--model`, `--effort` and `--conversation` options work here. Set `FIRMHAND_MLLD_BIN`
to select an absolute binary path instead of `mlld` on PATH. The launcher defaults to `MLLD_BOX=on`.
The working directory anchors relative paths; it is not a guarantee of filesystem isolation.

Plain `mlld agent/agent.mld` resolves `@root` to the installed agent, not the calling directory. Only live
`workspaceRun` can pin an unrelated workspace. The launcher sends a single `execute` request with the physical
working directory and model authorship. No Python host is involved. The mlld loop runs inside one `llm` call,
dispatches validated calls in order through the harness and runs each script in a fresh `@mlld/run` child.
`direct.mld` withholds protected output, clips long results and returns ordered results to the provider.

Both launchers use `discovery.mld` to select sources, build the environment, parse skill metadata and limit
excerpts. The host supplies OS facts and bounded file reads. Standalone reads trust from
`$FIRMHAND_HOME/config.json` (default `~/.firmhand/config.json`),
not the provider configuration. Personal `AGENTS.md` and skills apply even in an unknown or untrusted folder.
Only an explicit `trusted` entry under `projects` for the Git root (or working directory outside Git) enables:

- `AGENTS.md`, falling back to `CLAUDE.md` in each directory from the repository root down to the working directory.
- `.agents/skills` and `.firmhand/skills` at the root and working directory. Only metadata is listed. A later
  manual-only override hides an earlier skill of the same name.

Discovery follows symlinks inside the trusted project root and preserves the requested paths in the prompt.
Personal skill links must stay under `$FIRMHAND_HOME/skills`. Personal instruction links must resolve to Markdown
under `$FIRMHAND_HOME`, excluding sessions, workspaces and worktrees. An out-of-bounds `AGENTS.md` does not
prevent the safe `CLAUDE.md` fallback. Resume reuses the saved context instead of discovering it again.
When `firmhand` is on PATH, standalone lists configured MCP server names, not commands or connection details.

The launcher automatically saves each conversation under `$FIRMHAND_HOME/sessions` (default
`~/.firmhand/sessions`). It prints the session ID on stderr and includes `session` in the JSON reply.
Resume from the original working directory with either launcher:

```sh
sh /absolute/path/to/agent/direct.sh --resume SESSION --task "Explain the installation steps."
firmhand --history SESSION
firmhand --resume SESSION -p "Continue."
```

Both launchers share the session lock and verified conversation tape. Only the prepared tool results are
recorded, not a raw workspace run tape or full output log. A pending batch is saved before dispatch. Resume
reconstructs interrupted calls without running them again. The current provider configuration, not a destination
saved in history, controls where the next request goes. Changing provider, endpoint, gateway account or credential
requires `--allow-account-change` for that invocation. Plain file invocation without `direct.sh` does not create a
Firmhand session.

The prompt names the session's editable `transcript.json`. Edits replace the saved prefix, keeping the current
tool batch and results. If a provider rejects an edit, the previous context can be restored without repeating
the tools. An account change never authorizes that hidden fallback.

A local image in a user message in the editable transcript is frozen on save, not reread from the original
path on resume. Both launchers use the same session-relative `firmhand-image:` references. The standalone
writer accepts PNG, JPEG, GIF and WebP from the workspace, session attachments and temporary directories,
subject to `image_max_bytes` (20 MB maximum). Only the request copy expands verified snapshots. Missing,
changed or invalid images produce a text warning instead of sending the file.

The launcher needs `sha256sum` or `shasum`, and `flock` or Perl for the session lock. Context discovery uses
`realpath`, `head -c` and `iconv`. Local images also use `od` and `base64`; `file:` URL decoding uses Perl.

For `auth: "api_key"`, export the selected provider's key before starting the launcher. The launcher passes only
that provider key to the workspace interpreter, not to child commands. It checks that child scripts cannot
redeclare a parent credential source ([mlld #723](https://github.com/mlld-lang/mlld/issues/723)) before the first
provider request. Older builds without that protection refuse keyed execution. Use a current build or `firmhand -p`.

If the working directory or an ancestor contains `mlld-config.json`, use `firmhand -p` instead. The standalone
launcher stops rather than skip the hosted write preflight and model-authored policy session.
