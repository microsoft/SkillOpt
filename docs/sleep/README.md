# SkillOpt-Sleep 😴 — deployment-time companion (preview)

**SkillOpt-Sleep** applies SkillOpt's discipline to your *own daily usage*. It gives a
local coding agent a nightly **sleep cycle** that reviews your past sessions, replays
your recurring tasks on your own API budget, and consolidates what it learns into
**validated** long-term memory and skills — behind a held-out gate, staged for your
review. It requires **no weight training** and adds no separate optimization loop to
normal agent requests.

> **Preview.** This is an early preview we are actively iterating on; interfaces and
> defaults may change. The engine lives in the top-level [`skillopt_sleep/`](https://github.com/microsoft/SkillOpt/tree/main/skillopt_sleep)
> package with **zero dependency** on the paper's `skillopt/` code (the validation gate
> is vendored).

## How it works

One "night":

```
harvest Claude Code / Codex / VS Code Copilot / Cursor / Pi / OpenCode transcripts → mine recurring tasks → replay via the configured backend (isolation varies by backend; mock/handoff make no network calls)
   → consolidate (reflect → bounded edit → GATE on real held-out tasks)
   → stage proposal → (you) adopt
```

It synthesizes **SkillOpt** (validation-gated bounded text edits), **Claude Dreams**
(offline consolidation; review-then-adopt), and the **agent-sleep** idea (short-term
experience → long-term competence).

The optional `gate_no_regression` config key strengthens the aggregate gate.
It defaults to `false` for compatibility; when set to `true`, every validation
task must preserve or improve its score under the configured `gate_metric`.
The check applies to intermediate skill and memory candidates and to the fresh
final replay. A missing task result or non-finite task score also blocks the
candidate; an absent numeric score aborts evaluation. Task-level changes are
included in `report.md`, `report.json`, `diagnostics.json`, the CLI's `--json`
output, and the evidence log.

The optional `gate_edit_ablation` config key records, for each accepted edit,
how the held-out score compares with and without it. It defaults to `false`.
When set to `true`, each skill or memory candidate the night accepts is
replayed on the same validation tasks once per edit, each time without that one
edit. The result is an `edit_ablation` row per edit on that trial: the gate
score with and without the edit, an `observed_change` of `higher_with_edit`,
`no_change`, `lower_with_edit`, or `unmeasured`, the validation tasks whose
score differs, and the edit's `source_task_ids` and `source_session_ids`.

Read every row as an observed change on one replay, not a causal attribution.
The "with" score is the replay that passed the gate, so it is selected for
being high, while each "without" score is one further replay; rows therefore
lean toward `higher_with_edit`. A nondeterministic backend or judge can move
any row by noise, and where the response cache serves a replay, repeating the
ablation returns the same result instead of a new sample. Leave-one-out also
says nothing about interactions: two edits that are each redundant given the
other both show `no_change`.

The rows are report-only, and ablation runs last: after the final gate
decision, the held-out test replay and every per-skill fan-out group. No
decision reads the rows and no ablation replay can spend budget that a decision
still needs, so the accepted edits and documents are the same with the key on
or off. A candidate that the final decision rejects is not ablated. A candidate
with one edit needs no extra replay, because the trial already compared the
document with and without it; a candidate with N edits costs up to N validation
replays. Those replays are ordinary model calls: their tokens are included in
the report's `tokens used` and count toward `max_tokens_per_night`, which is
checked before each of them. Replays that do not start leave their rows
`unmeasured` and add one `edit ablation` entry to the budget note. With
`gate_mode` set to `off` there is no validation replay to compare against, so
the key has no effect. Rows are included in `report.md`, `report.json`,
`diagnostics.json`, the CLI's `--json` output, and the evidence log; in
multi-skill fan-out, each group's rows are in the evidence log.

An ablation replay that fails does not fail the night, because every decision
is already final when it runs. Its row is `unmeasured` with the error in its
note, the ablation replays still to come in that consolidation do not start
and say so in their notes, and a `gate` / `edit_ablation_failed` event is
written to the evidence log. The night is staged as it would be with the key
off. Errors that pause or stop the whole cycle (pending handoff calls, the
Cursor backend's fail-closed errors, staging errors) still do.

Ablation events are written after every decision, so in multi-skill fan-out
they sit together at the end of the evidence log instead of next to their
group's other events. Each `edit_ablation` and `edit_ablation_failed` event
therefore carries `skill` (the fan-out group's skill name, empty for the
night's aggregate run), `night`, and `trial_index` (the position of its trial
among that run's gate trials).

The optional `gate_train_check` config key adds a condition to an accept. It
defaults to `false`. A night's validation slice is a fraction of that night's
tasks and can be a handful, so a rule that damages the agent can still come out
ahead on it. When the check is on, a candidate the validation gate would accept
is also replayed on tonight's real training tasks (recalled tasks included,
dream variants not). It is rejected when two things hold: its mean score there,
under the configured `gate_metric`, is lower than the current documents' by
more than `gate_train_margin` (default `0.1`, a number between 0 and 1), and at
least two more of those tasks got worse than got better. A task counts as worse
or better on any strict change of its score under `gate_metric`, with no
per-task tolerance. Under `hard` that is a flip, so one task flipping can never
decide a night. Under `soft` and the default `mixed` a small soft-score change
on a second task counts too: one flip plus a 0.01 soft dip elsewhere is two
worse and none better, and the same flip plus a 0.01 soft gain elsewhere is one
worse and one better.

These tasks are not held out, since reflection drew on tonight's failures, so
scoring higher on them proves nothing and the check never accepts anything the
validation gate rejected. Scoring clearly lower on them, in particular breaking
tasks the current documents already handle, is not explained by overfitting,
which is why the comparison is used only to reject. Each candidate is compared
with the documents it would replace: a skill candidate with the night's
training replay, a memory candidate with the training replay that follows the
skill step. On a backend with an attempt cache (the CLI backends) that replay
is served from the draws the skill's own check just made, so the memory
candidate's baseline is those same numbers; a backend without a cache draws
again. The margin applies per candidate, not per night.

The check costs one replay of the training tasks for each candidate that
passes validation. Tasks judged by a rubric are judged once more each in that
replay, and with separate target and optimizer backends that judging is an
optimizer call. The replay belongs to the edit step that proposed the
candidate, so its tokens count toward `max_tokens_per_night`. Under a budget
that binds, turning the check on can therefore leave a later step unstarted
even on a night where it rejects nothing: the memory edit, a later fan-out
group, the final validation replay or the held-out test replay. Each of those
is the budget's ordinary conservative skip (the night keeps fewer changes or
reports fewer scores, never more), and the budget note names what was skipped.

Treat the check as a cheap backstop against large, broad damage, not as a
second validation set. In the fault-injection study it was measured on rules
proposed in place of reflection; such rules are independent of the training
tasks, which makes those tasks an unbiased sample several times the size of
the validation slice, the most favourable case for the check. On candidates
written by reflection its benefit is unmeasured, and it was not compared with
a larger `val_fraction` or with `gate_no_regression`.

A task with a missing or malformed score counts as worse, and a non-finite
mean rejects the candidate. The check is skipped when `gate_mode` is `off` and
when the validation slice is not disjoint from training; on such a night the
report header says `skipped` instead of `enabled`. The gate records
(`train_check`, in `report.json`, `diagnostics.json`, and the CLI's `--json`
output) and the evidence log (`gate` / `train_check`) keep both arms and every
task-level change; `report.md` shows the two means and the counts. These
records are written only when the check is enabled. `gate_train_check` must be
a boolean and, when it is `true`, an invalid margin raises before consolidation
makes any model call.

To measure the gate with and without this key on a public benchmark, run
`python experiments/sleep_gate_study/gate_study.py` from a source checkout
(fault injection of fixed rules and the multi-night recipe, both through
`dream_consolidate`). It is a study script, not part of the installed package.
Every command but `materialize` needs `--store`, the SQLite file it reads and
writes. `--offline` runs it on a committed fixture with no key and no network;
live runs need `--live`.

Rule-based heading checks are intentionally additive. `section_present` keeps
its legacy strict behavior for existing task sets: an ATX heading cannot append
text after the requested name. Use `section_contains` when a numbered,
bilingual, or annotated ATX Markdown heading should pass; it matches the
requested text literally and case-insensitively within the ATX heading only,
not in bold lines, labels, or ordinary body text. Both operators are shape-only
checks and should be paired with an outcome check or substantive rubric.

> **Data boundary.** Harvesting is local and read-only. The `mock` backend makes no
> provider calls. A real backend, however, sends truncated excerpts from harvested
> sessions and derived tasks to the provider you select for mining, replay, judging,
> and reflection. Outbound prompts are not currently guaranteed to be secret-free;
> review your transcript source and provider policy before running on sensitive
> projects. For a reviewable workflow, harvest to a task file, inspect/redact it, mark
> it `"reviewed": true`, and then replay that file with the real backend.
>
> The Cursor source reads local user/assistant message text, explicit turn errors,
> and tool names, but excludes tool arguments, tool outputs, and non-message records.
> Known secret-shaped strings are redacted as defense in depth. The Cursor backend
> sends prompts through `cursor-agent`; ordinary calls use read-only Ask mode in an
> empty temporary workspace with project files denied. Cursor tool-aware replay is
> temporarily disabled pending live permission-boundary validation.
> Cursor and the model provider selected by Cursor may therefore receive
> transcript-derived content.
>
> The VS Code Copilot source reads local user-entered prompts, visible assistant
> Markdown, and tool names from confirmed GitHub Copilot Chat requests. It
> excludes system notifications, reasoning, tool inputs/outputs, rendered
> context, and account/model metadata. Known secret-shaped strings are
> redacted, but this remains defense in depth rather than a guarantee.
>
> The Pi source reads local sessions below `~/.pi/agent/sessions`, retaining
> user/assistant text, tool names, and lexical feedback found in user text. It
> excludes thinking, tool arguments, tool outputs, images, and unrelated
> metadata. The absolute project `cwd` from the session header is retained for
> scope filtering and may appear in miner prompts sent to a real backend and its
> provider. Known secret-shaped strings in retained message text are redacted
> only as defense in depth.
> The Pi backend uses the installed, authenticated Pi CLI to contact the user's
> selected model provider. Calls disable tools, skills, context files, extensions, prompt
> templates, themes, and session writes, while retaining Pi authentication and
> model configuration. Pi's offline startup mode also prevents configured
> npm/git package installation, package updates, and model-catalog refresh; it
> does not prevent the selected provider call. This is not a guarantee of
> permanent or complete isolation. Review the provider's retention and privacy
> policy before sending transcript-derived prompts from sensitive sessions.
>
> By default, each stateful night also writes a local `evidence.jsonl` under
> the project staging tree (beside the report when one is staged); dry-runs
> write evidence under the configured Sleep state directory. The log contains
> best-effort-redacted, per-field-truncated copies
> of miner, replay, judge, and reflection prompts and replies. Treat it as
> sensitive local data and apply an appropriate retention policy. Set
> `"evidence_log": false` to disable it; setting `"redact_secrets": false`
> deliberately disables this defense-in-depth redaction.

### Optimizer feedback boundary

Judge evidence and optimizer feedback have different trust and retention needs.
`ReplayResult.fail_reason` and `judge_rationale` retain the raw scoring evidence
for replay results and audit surfaces such as diagnostics and `evidence.jsonl`.
Reflection, contrastive reflection, and slow update instead consume
`optimizer_feedback`, which is a semantic projection intended to describe the
user-visible behavior to improve.

For a rule judge, the separation looks like this:

| Stage | Example |
|---|---|
| Mined check | `{"op":"regex","arg":"(?im)^\\s*ROUTE:...$","description":"Route recurring consultation requests through the consultation utility."}` |
| Raw audit evidence | `failed: regex=(?im)^\s*ROUTE:...$` |
| Before this boundary | The raw failure could be copied into reflection, encouraging a rule that imitates the regex. |
| Optimizer feedback now | `Route recurring consultation requests through the consultation utility.` |
| Reviewable proposal | A general routing instruction, without the regex or check expression. |

The deterministic integration regression in
`tests/test_optimizer_feedback_flow.py` carries that description through mining,
replay, reflection, the validation gate, and staging: its synthetic rule score
moves from 0.0 to 1.0 while the proposal remains free of the regex. That proves
useful signal survives this specific rule-judge path; it is not evidence that
optimization quality is preserved for every judge type or real workload.

Descriptions are a targeted projection, not a universal sanitizer. They are
expected to be trusted, operator- or miner-provided semantic statements. A regex
description that literally copies its pattern is rejected, but arbitrary prose
may still contain unsafe, sensitive, misleading, or prompt-like content. Do not
treat this channel as an adversarial-input boundary, and continue to review mined
tasks and staged proposals before adoption. Raw evidence files remain sensitive
local artifacts even though they are excluded from optimizer prompts.

Non-rule judges have no structured check from which the engine can reliably
derive a safe semantic explanation. A failed exact, rubric, or legacy
deserialized result therefore receives the generic optimizer message:

```text
The response did not satisfy the task's evaluation criteria.
```

This fail-closed fallback prevents an exact/rubric judge rationale such as
`private-evaluator-expression: expected internal label X` from becoming learning
context, but it also removes potentially useful information about how the answer
was deficient. The change contains verifier leakage; it does **not** establish
that optimization quality is preserved for non-rule tasks. Restoring richer
feedback requires a future typed, explicitly learning-safe feedback API rather
than reusing raw judge rationale.

## How to use it

### Quickest path: the `skillopt-sleep` CLI (pip)

```bash
pip install skillopt        # installs the engine + the `skillopt-sleep` command
skillopt-sleep dry-run      # harvest + mine + replay, report only; stages nothing
skillopt-sleep run          # a full nightly cycle; the proposal is staged for review
skillopt-sleep status       # show state + the latest staged proposal
skillopt-sleep adopt --legacy       # apply a reviewed managed proposal
skillopt-sleep adopt --skill NAME   # adopt one staged skill (repeatable)
skillopt-sleep adopt --all-skills   # adopt every still-pending fan-out skill
skillopt-sleep schedule     # install a nightly cron entry for this project
```

> **Version note.** This page tracks `main`. PyPI 0.2.0 provides the base
> commands above. Cursor source/backend/plugin support, VS Code Copilot
> transcript harvesting, Pi source/backend support, Sleep handoff, non-Azure
> OpenAI-compatible endpoints, OpenCode Sleep source/backend support, and
> `--preferences`, multi-skill fan-out, and reviewed subset adoption landed
> later and require a source install from `main` until the next release.

The per-agent integrations below still come from the repo; the CLI above is the
standalone, pip-only way to run a cycle. Claude Code, Codex, Cursor, Copilot, and
Devin wrap the shared engine. OpenClaw is a separate reference adaptation and has
its own setup.

One engine, thin per-agent shells (see [`plugins/`](https://github.com/microsoft/SkillOpt/tree/main/plugins)):

| Platform | Folder | Install |
|---|---|---|
| **Claude Code** | [`plugins/claude-code`](https://github.com/microsoft/SkillOpt/tree/main/plugins/claude-code) | `/plugin marketplace add ./plugins/claude-code` → `/skillopt-sleep` |
| **Codex** | [`plugins/codex`](https://github.com/microsoft/SkillOpt/tree/main/plugins/codex) | `bash plugins/codex/install.sh` → `skillopt-sleep` skill |
| **Cursor** | [`plugins/cursor`](https://github.com/microsoft/SkillOpt/tree/main/plugins/cursor) | `bash plugins/cursor/install.sh` → `/skillopt-sleep` |
| **Copilot** | [`plugins/copilot`](https://github.com/microsoft/SkillOpt/tree/main/plugins/copilot) | register `plugins/copilot/mcp_server.py` as an MCP server |
| **Devin** | [`plugins/devin`](https://github.com/microsoft/SkillOpt/tree/main/plugins/devin) | register `plugins/devin/mcp_server.py` as an MCP server |
| **OpenClaw** | [`plugins/openclaw`](https://github.com/microsoft/SkillOpt/tree/main/plugins/openclaw) | adapt the reference wrapper and paths for your installation |

### Codex replay provenance

Codex backend calls carry a `[skillopt-sleep:codex-engine:v1]` prefix so the
harvester can exclude engine-generated attempt, judge, reflection, and tool
sessions, including custom prompt templates. Ordinary user sessions that quote
headings such as `## TASK` or `## CURRENT SKILL` remain eligible for harvesting.
Legacy tool-replay sessions are recognized by their complete prompt structure.

### Claude replay provenance

Claude backend calls carry a `[skillopt-sleep:claude-engine:v1]` prefix, the
same kind of marker as the Codex one above. The harvester drops a single-turn
Claude session only when its prompt starts with that prefix, so engine-generated
attempt, judge, reflection, miner, and tool sessions are excluded whatever
prompt template produced them, including custom templates. An ordinary session
that quotes an engine prompt, or the prefix itself, later in a message remains
eligible for harvesting. Sessions written by releases that predate the prefix
are still recognized only by the older fixed prompt markers.

### Configuration files

Sleep reads `~/.skillopt-sleep/config.json`, falling back to `config.yaml` or
`config.yml` when the earlier names are absent. YAML requires PyYAML.
Save new files as UTF-8. Existing files written with the system's legacy
encoding (for example, GBK or cp1252) are still readable under that locale:
Sleep tries UTF-8 first, then the system encoding, and warns when the latter is
used. Open the file with its original encoding and save it as UTF-8 before
moving it to a machine with a different locale. Sleep does not rewrite it.

An existing file that cannot be decoded, parsed, or read stops the command
with a configuration error and exit code 2; it does not discard your settings
and run with default budgets. Explicit CLI flags still override loaded values.

#### Claude replay isolation

The `claude` replay backend uses `--bare` when `ANTHROPIC_API_KEY` is set.
Without an API key, including subscription/OAuth login, it uses `--safe-mode`
only when the installed CLI advertises that option in a successful `--help`
probe. The capability result is cached for that backend instance. A missing,
failed or timed-out probe refuses replay; it never falls back to an unisolated
call. Upgrade Claude Code, configure an API key or choose another backend if
neither mode is available. SkillOpt does not inspect the user's Claude
configuration or credentials to select a mode.

Safe mode excludes user-level `CLAUDE.md`, skills, plugins, hooks and MCP
customizations while preserving normal authentication and model selection.
**Admin-managed (policy) settings still apply**; this is not an OS sandbox or a
way to bypass organizational policy. The modes actually selected during each
night appear in `diagnostics.json` (`claude_isolation_modes`) and report notes,
including separate optimizer/target roles when configured.

### Harvest filters (environment)

Harvest keeps what you typed and drops what a machine wrote. Four environment
variables extend the built-in filters. They apply to the Claude Code source and
are read when the process starts, so set them in the shell or in whatever runs
the night:

| Variable | Effect |
|---|---|
| `SKILLOPT_SLEEP_AGENT_MARKERS` | Comma-separated markers. A session whose **first** user prompt contains one is dropped entire — for prompts written by another tool's sub-agent (memory observers, critic agents, hook-driven runs). |
| `SKILLOPT_SLEEP_NEG_FEEDBACK` | Extra comma-separated phrases, in any language, that count as you disapproving of the previous answer. |
| `SKILLOPT_SLEEP_POS_FEEDBACK` | The same, for approval. |
| `SKILLOPT_SLEEP_REPEAT_MIN_SESSIONS` | Sessions a prompt prefix must recur in before the repeats are treated as one template (default `0`: off; `3` is the usual opt-in, `0` turns a configured value back off). |

The first three cover a tool whose prompt template you can quote, and the
filter they feed is exact: it checks the session's first user prompt against
each marker. A nightly hook that summarises the previous session — the shape
that fills a harvest window without your ever typing anything — is the case
they exist for:

```bash
# the hook's own template, as its first line appears in the transcript
export SKILLOPT_SLEEP_AGENT_MARKERS="Below is a conversation log from a coding session"
```

`SKILLOPT_SLEEP_REPEAT_MIN_SESSIONS` covers the templates you cannot quote, but
recurrence is not proof of who wrote a prompt, so it is **off by default**. A
single-turn session that shares its first 120 characters of prompt with `N`
others in the same harvest window is dropped *before* `--max-sessions` is
applied, so the repeats cannot consume the cap the way they did in #319 — but
only once you opt in with a value for `N` (3 is the usual choice). The reason
for the default: three people asking for a code review against one long shared
checklist are structurally identical to a hook re-running itself — one turn, one
long common prefix, a different task after it — and losing a real task is worse
than harvesting a hook's summary sessions. Set the variable for a project whose
recurring sessions you have recognized. A session with a follow-up user turn is
never matched (it is interactive by definition), and neither is a prompt shorter
than the prefix — a real one-shot request repeats entirely rather than sharing a
long boilerplate header.

`harvest` and the progress output of `run` / `dry-run` report what was dropped,
so a night that looks empty is explainable:

```text
[sleep] 120 sessions -> 40 tasks (skipped: 297 repeated-template sessions, 2 past the session cap)
```

With the filter off (the default) nothing is dropped by it, `--max-sessions`
still bounds how many transcripts are read, and the note reports only the cap.

### VS Code GitHub Copilot Chat

Use `--source copilot` to harvest local VS Code GitHub Copilot Chat sessions.
SkillOpt auto-detects stable and Insiders VS Code `User/workspaceStorage`
roots, plus the portable root when `VSCODE_PORTABLE` is available. Override
discovery with `--vscode-workspace-storage PATH`. Project scoping comes from
each storage entry's adjacent `workspace.json`, and entries without a safe
local mapping are skipped. `--source auto` retains Codex-then-Claude precedence
and does not select Copilot.

```bash
skillopt-sleep harvest --project "$(pwd)" --source copilot --progress
skillopt-sleep dry-run --project "$(pwd)" --source copilot --backend copilot
```

The source and backend are independent: `--source copilot` reads VS Code's
local history, while `--backend copilot` uses the separately installed and
authenticated GitHub Copilot CLI for mining, replay, judging, and reflection.
Inspect harvested tasks before using a real backend on sensitive projects.

The managed scheduler does not preserve `--source` or
`--vscode-workspace-storage`. Before scheduling this source, put
`"transcript_source": "copilot"` and, for a nonstandard root,
`"vscode_workspace_storage": "/absolute/path/to/workspaceStorage"` in
`~/.skillopt-sleep/config.json`.

### Pi

Pi transcript harvesting and model execution are independent. Use `--source pi`
to read local session JSONL files below `~/.pi/agent/sessions`, or set
`--pi-home` to the parent directory that contains `agent/sessions` (the default
is `~/.pi`). The source alone does not require Pi CLI installation or provider
authentication. Pi is never selected implicitly:
`--source auto` retains Codex-then-Claude precedence.

`--backend pi` uses a locally installed and authenticated Pi CLI for real
model-provider calls during mining, replay, judging, and reflection. Select its
executable with `--pi-path` and override its configured model with `--model`:

```bash
skillopt-sleep run --project "$(pwd)" \
  --source pi --backend pi --pi-path /absolute/path/to/pi \
  --model provider/model --max-sessions 5 --max-tasks 3 --progress
```

These calls disable tools, skills, context files, extensions, prompt templates,
themes, and session writes, but still use the user's Pi authentication and model
configuration. They also enable Pi's offline startup mode to prevent configured
npm/git package installation, package updates, and model-catalog refresh; the
selected model provider is still contacted. Treat those controls as bounded
invocation setup, not permanent or complete isolation. A real Pi backend sends
transcript-derived prompts to the provider configured in Pi; inspect that
provider's retention and privacy policy first. The `mock` and `handoff` backends
make no network calls.

The managed scheduler records the backend but does not preserve `--source`,
`--pi-home`, `--pi-path`, or `--model`. Before scheduling Pi, set
`transcript_source`, `pi_home`, `pi_path`, and `model` in
`~/.skillopt-sleep/config.json`. Use an absolute `pi_path` and verify the
scheduled account's Pi authentication.

### OpenCode

Use `--source opencode` to read local OpenCode SQLite history without launching
the CLI or requiring login or provider access. It is not selected by
`--source auto`. See the
[CLI reference](../reference/cli.md#opencode-source-and-backend) for database
selection and the retained-data boundary.

For model calls, install and configure OpenCode using its
[official documentation](https://opencode.ai/docs/), then confirm the CLI is
available with `opencode --version`.

`--backend opencode` sends SkillOpt's model calls for mining, plain task replay,
judging, and reflection through an installed OpenCode CLI, using the user's
existing login, provider environment variables, and file-based global
configuration. Select a binary and model only when the OpenCode defaults are
not suitable:

```bash
skillopt-sleep run --project "$(pwd)" \
  --source opencode --backend opencode \
  --opencode-path /absolute/path/to/opencode --model provider/model
```

Plain calls disable project configuration, model-initiated tool invocation,
external plugins, and configured MCP servers. SkillOpt stops before the model
call if it cannot confirm that every resolved MCP server is disabled.

Tool-aware replay is disabled by default. Enable it with
`--opencode-tool-replay` or `"opencode_tool_replay": true` for tasks whose rule
judge contains a `tool_called` check. It exposes temporary synthetic tools with
randomized names and fixed results, verifies which tools OpenCode actually
invokes, and denies all other tools. Historical tool arguments and results are
not retained or replayed.

Both modes continue to use OpenCode's normal data directory and file-based
global configuration. Calls may therefore appear in session history, and global
custom JS/TS tools may initialize, although SkillOpt does not allow the model to
invoke them. See the
[CLI reference](../reference/cli.md#opencode-source-and-backend) for complete
configuration, history, and isolation details.

For scheduled runs, configure the source, database, executable, and model in
`~/.skillopt-sleep/config.json` as needed. Set `opencode_tool_replay` to `true`
there to opt in to tool-aware replay.

### Cursor

Cursor transcript harvesting and model execution are independent. Use
`--source cursor` to read
`~/.cursor/projects/<workspace>/agent-transcripts/*/*.jsonl`; `--scope invoked`
uses Cursor's recorded workspace path, with the sanitized storage directory as
a fallback, while `--scope all` scans every Cursor workspace. Use
`--cursor-home` for a different Cursor home. `--source auto` keeps its existing
Codex-then-Claude precedence and does not select Cursor.

`--backend cursor` requires an installed, authenticated `cursor-agent`. If it is
not on `PATH`, select it with `--cursor-path`, `SKILLOPT_SLEEP_CURSOR_PATH`, or
the `cursor_path` config key. Select a model with `--model` or
`SKILLOPT_SLEEP_CURSOR_MODEL`. Point adoption at a project Cursor skill rather
than at the plugin's workflow skill:

```bash
skillopt-sleep run --project "$(pwd)" \
  --source cursor --backend cursor \
  --target-skill-path .cursor/skills/skillopt-sleep-learned/SKILL.md \
  --max-sessions 5 --max-tasks 3 --progress
```

The target skill is supplied to Cursor as prompt text; it is not invoked as a
native skill. `--project` selects transcript scope, target files, state, and
staging, but ordinary Cursor calls cannot inspect that project's files. The
current backend therefore evaluates textual guidance rather than end-to-end
repository, CLI, browser, or service workflows.

Cursor tool-aware replay is temporarily disabled pending live Cursor
permission-boundary validation. If a task contains a `tool_called` check, the
Cursor backend exits nonzero before starting Agent mode and does not stage,
adopt, or advance state. Use another backend for those tasks.

The initial harvest window is 72 hours. Set `--lookback-hours N` explicitly when
older sessions should be considered; `0` scans all history subject to the
session limit. A stateful `run`, even with no mined tasks, advances the harvest
checkpoint for that project and transcript source — each source keeps its own
window, so a run of one source never hides another source's sessions. Use
`harvest` or `dry-run` to inspect counts first. A real-backend
`dry-run` still incurs provider calls and spend, and session/task limits are not
hard call, token, time, or monetary budgets.

The managed scheduler records only the project, backend, time, and optional
auto-adopt setting. It does not preserve Cursor source, home, CLI path, model, or
target-skill flags. Before `skillopt-sleep schedule --backend cursor`, put
`transcript_source`, `cursor_home`, `cursor_path`, `model`, and
`target_skill_path` in `~/.skillopt-sleep/config.json`. The target may remain
project-relative as `.cursor/skills/skillopt-sleep-learned/SKILL.md`. Use an
absolute `cursor_path` and verify that the scheduled account is already
authenticated, because cron and Task Scheduler may run with a minimal
environment.

To use DeepSeek, vLLM, Ollama, or another Chat Completions server, see
**[OpenAI-compatible endpoints](openai-compatible-endpoints.md)**. That guide also
documents the separate HTTPS-only boundary for Azure managed-identity credentials.

Deterministic proof (no API key):
`python -m skillopt_sleep.experiments.run_experiment --persona researcher --assert-improves`.

### Nightly token budget

`max_tokens_per_night` in `~/.skillopt-sleep/config.json` (default `400000`)
stops a `run` or `dry-run` from starting more model work once tonight's spend
reaches it. The cycle checks the budget before the consolidation, before its
skill and memory edit steps, before its final validation replay, before the
held-out test replay, and before each per-skill fan-out group. Steps that did
not start are listed in a note in `report.md`, for example
`max_tokens_per_night reached (431870 of 400000 tokens); skipped: memory edits, final validation replay`.
With `gate_edit_ablation` on, the ablation replays run after all of these
steps, are checked against the budget one replay at a time, and count toward
the same spend.

When the final validation replay is skipped, the gate decides from the
validation replay that already scored the same skill and memory: the baseline
replay when no edit was kept, or the trial replay of the last edit that was
kept. That replay is complete, so no decision rests on partial evidence, and
it is not repeated. This matters for replays the response cache does not
serve, such as tool replay or a call that failed or timed out, which would
otherwise start the model again.

```json
{"max_tokens_per_night": 200000}
```

Set the value to `0` or `null` for no budget. Anything other than a whole,
non-negative number stops the run with an error before any model call. There
is no elapsed-time budget.

This is not a hard cap. A step that has started always finishes, so a night
can end above the budget by the cost of one step: the first replay of the
validation and training tasks, one edit step (a training replay, a reflect
call and a validation replay of the candidate; with `dream_rollouts` set to K,
K attempts per training task; with `gate_train_check`, a replay of the
training tasks for a candidate that passes validation), the final validation
replay, or the held-out test replay. Each fan-out group that starts runs its own first replay.

Spend comes from the backend's token counter, the one the report header prints
as `tokens used`. The header shows the backend's running total and the note
shows tonight's spend; they are equal unless a caller reuses one backend object
across nights. What the counter covers depends on the backend:

- CLI backends estimate tokens from prompt and reply length. LLM task mining and
  contrastive reflection (`dream_rollouts` above 1) call the model directly and
  are not counted.
- `azure_openai` adds the usage reported by the API to that estimate, so it
  counts mining, and replay and reflect calls count roughly twice.
- `handoff` counts the prompt and answer text of the current round. A budget
  check that finds unanswered prompts pauses the round for answers instead of
  stopping it, so a round only stops on the budget once every counted call has
  a real answer.
- `mock` reports no usage and never reaches the budget.

A night that stops on the budget still advances the harvest checkpoint, so its
sessions are not mined again, and skipped work is not retried on a later night.
Tonight's tasks stay in the task archive, which later nights only use through
`recall_k`.

### Opt-in: per-skill fan-out

Set `"multi_skill_fanout": true` in `~/.skillopt-sleep/config.json` to add an
independent gate result and reviewable proposal for every explicit skill hint
mined that night. `multi_skill_report` remains a compatibility alias:

```json
{"multi_skill_fanout": true}
```

This runs one additional consolidation per group (including a catch-all group when
hinted and unhinted evidence are mixed), so it multiplies backend calls and token
use; configured dream rollouts and synthetic variants multiply the per-group work
too. Each group inherits the configured edit budget, gate mode/metric,
`gate_no_regression`, `gate_edit_ablation`, `gate_train_check`,
`gate_train_margin`, `dream_rollouts`, `dream_factor`, `recall_k`, and
`evolve_skill`. Recalled archive tasks are restricted to that same skill hint;
shared memory is read-only in fan-out runs. Setting `evolve_skill` to `false`
therefore disables per-skill proposals as well as the managed skill proposal.

Each explicitly hinted group resolves and reads its own live `SKILL.md` before
consolidation, so its staged proposal preserves that skill's baseline. Missing,
ambiguous, unreadable, aliased, or colliding skills are skipped and reported
instead of falling back to the managed document. Adoption remains review-driven:
choose fan-out proposals with `adopt --skill NAME` or `--all-skills`, and use
`adopt --legacy` for a co-staged managed skill/memory pair. `auto_adopt` never
promotes the per-skill fan-out. Nights containing only the managed catch-all group
keep the existing single-consolidation behavior.

Resolution searches existing project-native `.agents/skills`, `.claude/skills`,
`.cursor/skills`, and `.devin/skills` directories, then the established Claude
home and plugin-cache roots. Add repeatable `--skill-root PATH` values when an
integration stores skills elsewhere. Relative roots resolve below `--project`.

### Opt-in: experience replay & dream rollouts

Two consolidation mechanisms, both default **off** (behavior is unchanged unless you
enable them). They strengthen the nightly update when your tasks have a clean
correctness signal; the validation gate still governs what ships.

| Config knob | Default | Effect |
|---|---|---|
| `dream_rollouts` | `1` | Run each task K times → learn from the good-vs-bad contrast (contrastive reflection). |
| `recall_k` | `0` | Associative recall — pull the K most-similar past tasks (from a persisted archive) into tonight's dream. |
| `dream_factor` | `0` | Add N lightweight synthetic variants of each task. |

Each of the K rollouts is a separate sample on both replay routes. A task whose
rule judge requires a tool call takes the tool route; there the rollout index
is forwarded as `sample_id`, so a backend without a real tool loop (Pi, Azure)
is asked K times and no longer reuses its first answer for every rollout.

The nightly cycle persists task split exposure separately from the capped recall
archive. Once a task has entered training, re-mining it or a recorded derivative
cannot move it into validation or test; validation exposure likewise prevents
later claims of pristine test coverage. This also applies to small-pool fallback
assignments across growing or shrinking nightly pools. Restored assignments emit
a warning when they reduce holdout coverage. If no disjoint validation pool
remains, the existing gate reports leakage and does not certify the edits.

### Paired A/B evalkit

Reports and PRs that claim "B beats A" should go through the shared evalkit
rather than quoting a single-run cell. One command pairs two conditions on one
fixed task manifest, runs McNemar's test, and reports a bootstrap CI on the
success-rate delta. The nightly gate is unchanged.

```text
python -m skillopt_sleep.evalkit --manifest tasks.json --a cond_a.json --b cond_b.json
```

See [`evalkit.md`](evalkit.md) for the id-set contract, task-cluster inference
over positional seed repeats, A/A checks, and the point-estimate-only published
RESULTS cell replay.

## Results

> 📊 **More results & analysis — the gate-safety stress test, experience-replay
> scaling, and the dream-diversity ablation — are in
> [`docs/sleep/RESULTS.md`](RESULTS.md).** The highlights:

**Controlled experiment recipe (not the shipping CLI defaults).** 5 nights × 10 new
real "today" tasks per night; the full held-out **test** split is scored before night
1 (baseline) and after night 5 (after); optimizer = GPT-5.5; single seed (42). The
experiments use the shipped consolidation and gate components, while the nightly CLI
and benchmark harnesses remain separate entry points. Numbers are absolute held-out
accuracy; **Δ** = `after − baseline` in percentage points.

**(a) End-to-end on real agents — [gbrain-evals](https://github.com/garrytan/gbrain-evals) `skillopt-v1`.**
Deficient seed skills go **0.00 → 1.00** on the held-out set with **both Claude Code
and Codex** as the target agent (all 4 seeds, including a real tool-use loop).

**(b) Experience replay scales the gain — SearchQA** (1,400-item held-out test,
SQuAD exact-match; target = GPT-5.5; **validation-gated**):

| Replay config (`dream_rollouts=5`) | Baseline → After | Δ (pts) |
|---|---|---|
| `recall_k=10` | 0.802 → 0.834 | +3.1 |
| `recall_k=20` | 0.803 → 0.848 | **+4.5** |
| full-history replay *(reference, not a shipping default)* | 0.796 → 0.851 | +5.6 |
| `recall_k=10`, `dream_rollouts=8` *(more dreaming, same recall)* | 0.798 → 0.835 | +3.7 |

The gain rises monotonically with how much relevant past experience is recalled. The
same SearchQA cell **without** the gate (`recall_k=10`) is 0.808 → 0.839 (+3.1).

**(c) Second benchmark — SpreadsheetBench** (280-item held-out test; the agent's
generated openpyxl code is executed and compared cell-by-cell to a golden workbook;
target = GPT-5.4-nano; gate-free + the output-contract guardrail): 0.279 → 0.314 (**+3.6**).

**(d) Honest scope.** These gains hold where tasks recur and have a checkable
correctness signal. On saturated or noisy benchmarks (e.g. a strong model already
near ceiling) the effect is **flat within run-to-run noise** — single-seed baseline
variance here is ±1–2 pts, so treat sub-~1.5 pt differences as noise. The validation
gate keeps the worst case bounded; keep it **on** by default.

## Learn more

The **low-level** API for staging one proposal per skill and adopting a reviewed
subset (`staged_skills` / `adopt_skills`, plus `status` and `adopt --skill`) is
documented in [`docs/sleep/multi-skill-staging.md`](multi-skill-staging.md).
That page also documents the opt-in nightly fan-out, where every hinted group
derives its proposal from its own resolved live `SKILL.md` while adoption remains
an explicit human decision.

See the [SkillOpt documentation index](../index.md), the
[CLI reference](../reference/cli.md), and the integration-specific READMEs under
[`plugins/`](https://github.com/microsoft/SkillOpt/tree/main/plugins).
